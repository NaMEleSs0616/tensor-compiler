"""Shared indexing and arithmetic for the C++ and Metal emitters."""
from math import isfinite, prod
from struct import unpack
from ..ir import POINTWISE, strides


def literal(value):
    number = unpack("=f", value.attrs[0])[0]
    if not isfinite(number):
        return "NAN" if number != number else ("INFINITY" if number > 0 else "(-INFINITY)")
    return f"{number:.9e}f"


def index(expr, source, target):
    if source == target:
        return expr
    shift = len(target) - len(source)
    terms = [
        f"(({expr}) / {step} % {out_dim}) * {in_step}"
        for dim, out_dim, step, in_step in zip(source, target[shift:], strides(target)[shift:], strides(source))
        if dim > 1
    ]
    return " + ".join(terms) or "0"


def vectorizable(kernel):
    return all(v.op in POINTWISE for v in kernel.body)


class Emitter:
    def __init__(self, kernel, buffers, *, metal):
        self.kernel = kernel
        self.buffers = buffers
        self.metal = metal
        self.names = {v: f"v{i}" for i, v in enumerate(kernel.body)}

    def load(self, value, idx):
        if value.op == "const":
            return literal(value)
        return f"arena[{self.buffers[value].offset} + ({idx})]"

    def vector_load(self, value, consumer):
        if value.op == "const" or value.size == 1 and value.shape != self.kernel.domain.shape:
            return f"splat({self.load(value, '0')})"
        if value.shape != consumer.shape and consumer.op != "reshape":
            lanes = ", ".join(self.load(value, index(f"i + {lane}", value.shape, consumer.shape))
                              for lane in range(4))
            return f"float4({lanes})" if self.metal else f"float4{{{lanes}}}"
        address = f"arena + {self.buffers[value].offset} + i"
        return (f"*reinterpret_cast<device float4*>({address})" if self.metal
                else f"load4({address})")

    def expr(self, v, vector):
        args = []
        for a in v.args:
            if a in self.names:
                args.append(self.names[a])
            elif vector:
                args.append(self.vector_load(a, v))
            else:
                idx = "i" if v.op == "reshape" else index("i", a.shape, v.shape)
                args.append(self.load(a, idx))
        x = args[0]
        op = v.op
        symbols = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
        if op in symbols:
            return f"{x} {symbols[op]} {args[1]}"
        if op in {"reshape", "broadcast"}:
            return x
        if op == "neg":
            return f"-{x}"
        if op == "transpose":
            rows, cols = v.shape
            return self.load(v.args[0], f"(i % {max(1, cols)}) * {rows} + i / {max(1, cols)}")
        if op in {"relu", "positive"}:
            return f"tc_{op}({x})"
        name = op if self.metal else f"tc_{op}"
        return f"{name}({x})"

    def body(self, *, vector=False, accumulator=None):
        lines = []
        for v in self.kernel.body:
            name = self.names[v]
            kind = "float4" if vector else "float"
            expr = accumulator if v is self.kernel.anchor else self.expr(v, vector)
            lines.append(f"{kind} {name} = {expr};")
            if v not in self.kernel.outputs:
                continue
            offset = self.buffers[v].offset
            if not vector:
                lines.append(f"arena[{offset} + i] = {name};")
            elif self.metal:
                lines.append(f"*reinterpret_cast<device float4*>(arena + {offset} + i) = {name};")
            else:
                lines.append(f"store4(arena + {offset} + i, {name});")
        return "\n".join(lines)

    def reduction(self):
        v = self.kernel.anchor
        source = v.args[0]
        axes, _ = v.attrs
        kept = tuple(j for j in range(len(source.shape)) if j not in axes)
        kept_shape = tuple(source.shape[j] for j in kept)
        red_shape = tuple(source.shape[j] for j in axes)
        ss = strides(source.shape)
        terms = [
            f"(i / {max(1, s)} % {max(1, d)}) * {ss[j]}"
            for j, s, d in zip(kept, strides(kept_shape), kept_shape) if d > 1
        ] + [
            f"(r / {max(1, s)} % {max(1, d)}) * {ss[j]}"
            for j, s, d in zip(axes, strides(red_shape), red_shape) if d > 1
        ]
        idx = " + ".join(terms) or "0"
        return (f"float acc = 0.0f;\n"
                f"for (size_t r = 0; r < {prod(red_shape)}; ++r) acc += {self.load(source, idx)};\n"
                + self.body(accumulator="acc"))
