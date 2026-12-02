"""JIT compilation, reusable arenas, dispatch, and per-kernel differential checks."""
import atexit
from array import array
import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import isfinite, isnan
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import RLock
from time import perf_counter

from ..codegen import cpp, metal
from ..ir import Value, topo
from ..passes import rewrite, schedule
from .allocator import plan


P = C.c_void_p
S = C.c_size_t
STR = C.c_char_p
SUFFIX = "dylib" if sys.platform == "darwin" else "so"
SOURCES = Path(__file__).resolve().parent
CXX = os.environ.get("TC_CXX", "clang++")
OPENMP = os.environ.get("TC_OPENMP", "").split()
_TEMP = tempfile.TemporaryDirectory(prefix="tensor-compiler-")
_LOCK = RLock()
_CACHE = {}
_JIT_FLAGS = ["-std=c++20", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
              "-Werror", "-Wno-unused-function", "-fPIC", "-shared"]


def _command(args):
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"{' '.join(map(str, args))}\n{proc.stderr}")


def _bind(lib, name, result, *args):
    func = getattr(lib, name)
    func.restype = result
    func.argtypes = args


@lru_cache(maxsize=None)
def _native(backend):
    filename = f"{backend}.{SUFFIX}"
    path = SOURCES.parents[1] / "build" / filename
    if not path.exists():
        path = Path(_TEMP.name) / filename
        src = SOURCES / ("metal_runtime.mm" if backend == "metal" else "cpu_runtime.cpp")
        flags = ["-fobjc-arc", "-framework", "Metal", "-framework", "Foundation"] if backend == "metal" else []
        _command([CXX, *_JIT_FLAGS, str(src), *flags, "-o", str(path)])
    lib = C.CDLL(str(path))
    _bind(lib, "tc_error", STR)
    if backend == "cpu":
        _bind(lib, "tc_open", P, STR)
        _bind(lib, "tc_close", None, P)
        _bind(lib, "tc_run", C.c_int, P, P)
        _bind(lib, "tc_run_many", None, C.POINTER(P), S, P)
        return lib, None
    _bind(lib, "tc_init", P)
    _bind(lib, "tc_destroy", None, P)
    _bind(lib, "tc_release", None, P)
    _bind(lib, "tc_compile", P, P, STR)
    _bind(lib, "tc_buffer", P, P, S)
    _bind(lib, "tc_contents", P, P)
    _bind(lib, "tc_dispatch", C.c_int, P, P, C.POINTER(P), C.POINTER(S), C.POINTER(S), S)
    ctx = _require(lib.tc_init(), lib, "Metal initialization")
    atexit.register(_shutdown_metal, lib, ctx)
    return lib, ctx


def _require(result, lib, operation):
    if not result:
        error = lib.tc_error()
        raise RuntimeError(f"{operation}: {error.decode(errors='replace') if error else 'native call failed'}")
    return result


@lru_cache(maxsize=1)
def metal_available():
    if sys.platform != "darwin":
        return False
    with _LOCK:
        try:
            _native("metal")
        except RuntimeError as exc:
            if str(exc) == "Metal initialization: No usable Metal device":
                return False
            raise
    return True


def _cpu_kernel(source):
    digest = sha256(source.encode()).hexdigest()
    folder = Path(_TEMP.name)
    src, binary = folder / f"{digest}.cpp", folder / f"{digest}.{SUFFIX}"
    if not binary.exists():
        src.write_text(source)
        _command([CXX, *_JIT_FLAGS, *OPENMP, str(src), "-o", str(binary)])
    lib, _ = _native("cpu")
    return _require(lib.tc_open(os.fsencode(binary)), lib, "CPU kernel load")


@dataclass(frozen=True, slots=True)
class Stats:
    backend: str
    graph_nodes: int
    optimized_nodes: int
    launches: int
    arena_bytes: int
    dispatch_seconds: float
    verified_kernels: int


@dataclass(frozen=True, slots=True)
class Execution:
    values: tuple
    stats: Stats


def _signature(roots):
    order = topo(roots)
    ids = {v: i for i, v in enumerate(order)}
    records = tuple((v.op, v.shape, tuple(ids[a] for a in v.args),
                     () if v.op == "input" else v.attrs) for v in order)
    data = tuple(v.attrs[0] for v in order if v.op == "input")
    return (records, tuple(ids[v] for v in roots)), data


class _Plan:
    def __init__(self, signature, backend, optimize):
        records, root_ids = signature
        values = []
        for op, shape, args, attrs in records:
            values.append(Value(op, shape, tuple(values[i] for i in args), attrs))
        self.roots = rewrite(tuple(values[i] for i in root_ids), optimize=optimize)
        self.graph_nodes = len(values)
        self.optimized_nodes = len(topo(self.roots))
        self.layout = plan(kernels := schedule(self.roots, fuse=optimize), self.roots)
        self.kernels = tuple(k for k in kernels if k.body[0].size)
        self.inputs = tuple(v for v in values if v.op == "input")
        self.backend = backend
        self.lib, self.ctx = _native(backend)
        self.cpu = []
        self.gpu = []
        self.verified = False
        self.gpu_buffer = None
        self.reference = None
        bytes_needed = self.layout.capacity * 4
        try:
            self.cpu_arena = (C.c_float * self.layout.capacity)()
            if backend == "metal":
                self.gpu_buffer = _require(self.lib.tc_buffer(self.ctx, bytes_needed), self.lib, "Metal arena")
                self.gpu_address = _require(self.lib.tc_contents(self.gpu_buffer), self.lib, "Metal arena mapping")
                self.reference = _native("cpu")[0]
            widths, heights = [], []
            for kernel in self.kernels:
                self.cpu.append(_cpu_kernel(cpp.generate(kernel, self.layout.buffers)))
                if backend == "metal":
                    source, (width, height) = metal.generate(kernel, self.layout.buffers)
                    handle = self.lib.tc_compile(self.ctx, source.encode())
                    self.gpu.append(_require(handle, self.lib, f"Metal JIT\n{source}"))
                    widths.append(width)
                    heights.append(height)
            self.cpu_dispatches = (P * len(self.cpu))(*self.cpu)
            n = len(self.gpu)
            self.dispatches = (P * n)(*self.gpu), (S * n)(*widths), (S * n)(*heights), n
            self.single_dispatches = tuple(((P * 1)(k), (S * 1)(w), (S * 1)(h), 1)
                                           for k, w, h in zip(self.gpu, widths, heights))
        except BaseException:
            self.close()
            raise

    def close(self):
        cpu_lib = self.reference or self.lib
        for handle in self.cpu:
            cpu_lib.tc_close(handle)
        self.cpu.clear()
        for handle in self.gpu:
            self.lib.tc_release(handle)
        self.gpu.clear()
        if self.gpu_buffer:
            self.lib.tc_release(self.gpu_buffer)
            self.gpu_buffer = None

    def upload(self, data, address):
        for v, raw in zip(self.inputs, data):
            buf = self.layout.buffers.get(v)
            if buf is not None and raw:
                C.memmove(address + 4*buf.offset, raw, len(raw))

    def verify(self):
        cpu_address = C.addressof(self.cpu_arena)
        for kernel, handle, dispatch in zip(self.kernels, self.cpu, self.single_dispatches):
            # Feed the CPU the exact inputs observed by this GPU kernel. This
            # tests each compiled kernel without accumulating upstream error.
            for v in kernel.inputs:
                if v.op == "const":
                    continue
                buf = self.layout.buffers[v]
                offset = 4*buf.offset
                C.memmove(cpu_address + offset, self.gpu_address + offset, 4*buf.length)
            _require(self.reference.tc_run(handle, cpu_address), self.reference, "CPU reference dispatch")
            _require(self.lib.tc_dispatch(self.ctx, self.gpu_buffer, *dispatch), self.lib, "Metal verification dispatch")
            for v in kernel.outputs:
                buf = self.layout.buffers[v]
                cpu = cpu_address + 4*buf.offset
                gpu = self.gpu_address + 4*buf.offset
                if C.string_at(cpu, 4*buf.length) == C.string_at(gpu, 4*buf.length):
                    continue
                vector = C.c_float * buf.length
                for i, (x, y) in enumerate(zip(vector.from_address(cpu), vector.from_address(gpu))):
                    if x == y or isnan(x) and isnan(y):
                        continue
                    if not (isfinite(x) and isfinite(y) and abs(x-y) <= 1e-4):
                        raise ArithmeticError(f"Metal differential check failed for {v.op}[{i}]: CPU {x}, GPU {y}")
        self.verified = True

    def run(self, data, verify):
        address = self.gpu_address if self.backend == "metal" else C.addressof(self.cpu_arena)
        self.upload(data, address)
        if self.backend == "metal" and (verify or not self.verified):
            self.verify()
            self.upload(data, address)
        start = perf_counter()
        if self.backend == "metal" and self.kernels:
            _require(self.lib.tc_dispatch(self.ctx, self.gpu_buffer, *self.dispatches), self.lib, "Metal dispatch")
        if self.backend == "cpu" and self.cpu:
            self.lib.tc_run_many(self.cpu_dispatches, len(self.cpu), address)
        elapsed = perf_counter() - start
        outputs = []
        for v in self.roots:
            values = array("f")
            if v.op == "const":
                values.frombytes(v.attrs[0])
                values *= v.size
            else:
                buf = self.layout.buffers[v]
                values.frombytes(C.string_at(address + 4*buf.offset, 4*buf.length))
            outputs.append(values)
        stats = Stats(self.backend, self.graph_nodes, self.optimized_nodes, len(self.kernels),
                      self.layout.capacity*4, elapsed, len(self.gpu) if self.verified else 0)
        return Execution(tuple(outputs), stats)


def execute(tensors, *, backend=None, optimize=True, verify=False):
    """Realize one or more roots in a combined graph. The first Metal run
    always checks every kernel. Pass verify=True to repeat the checks."""
    backend = backend or os.environ.get("TC_BACKEND") or ("metal" if metal_available() else "cpu")
    if backend not in {"cpu", "metal"}:
        raise ValueError(f"unknown backend {backend!r}")
    if backend == "metal" and not metal_available():
        raise RuntimeError("Metal is unavailable on this host")
    signature, data = _signature(tuple(t._v for t in tensors))
    key = signature, backend, optimize
    with _LOCK:
        compiled = _CACHE.pop(key, None)
        if compiled is None:
            compiled = _Plan(*key)
        _CACHE[key] = compiled
        if len(_CACHE) > 32:
            oldest = next(iter(_CACHE))
            _CACHE.pop(oldest).close()
        return compiled.run(data, verify)


@atexit.register
def clear_cache():
    with _LOCK:
        for compiled in _CACHE.values():
            compiled.close()
        _CACHE.clear()


def _shutdown_metal(lib, ctx):
    clear_cache()
    lib.tc_destroy(ctx)
