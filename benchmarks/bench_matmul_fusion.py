"""Compare warm native dispatch time and explicit arena traffic."""
import argparse
import math
from random import Random
from statistics import median

from tensor_compiler import Tensor, execute, metal_available
from tensor_compiler.ir import topo
from tensor_compiler.passes import rewrite, schedule


def scheduled_bytes(out, optimize):
    roots = rewrite((out._v,), optimize=optimize)
    kernels = schedule(roots, fuse=optimize)
    # Logical buffer traffic assumes each external buffer is read once per
    # kernel, with no claim about DRAM transactions or hardware cache hits.
    return 4*sum(sum(v.size for v in k.inputs if v.op != "const") + sum(v.size for v in k.outputs)
                 for k in kernels)


def run(sizes, repeats, backend):
    rng = Random(291)
    for n in sizes:
        def sample():
            return Tensor([rng.uniform(-1, 1)/math.sqrt(n) for _ in range(n*n)], shape=(n, n))

        out = (sample() @ sample() + Tensor([rng.uniform(-0.2, 0.2) for _ in range(n)])).gelu()
        results = []
        for optimize in (False, True):
            trials = [execute((out,), backend=backend, optimize=optimize)]
            trials.extend(execute((out,), backend=backend, optimize=optimize) for _ in range(repeats))
            stats = trials[-1].stats
            seconds = median(result.stats.dispatch_seconds for result in trials[1:])
            traffic = scheduled_bytes(out, optimize)
            print(f"{backend:5} {n:5} {'fused' if optimize else 'unfused':7} "
                  f"{stats.launches:3} launches  {1e3*seconds:9.3f} ms  "
                  f"{traffic/seconds/1e9:8.3f} effective GB/s  "
                  f"{2*n**3/seconds/1e9:8.3f} matmul GFLOP/s  "
                  f"{len(topo((out._v,))):3} SSA values", flush=True)
            results.append(trials[-1].values[0])
        if backend == "cpu":
            assert results[0].tobytes() == results[1].tobytes(), "CPU fusion changed benchmark bits"
        else:
            assert all(abs(x-y) <= 1e-4 for x, y in zip(*results)), "Metal fusion exceeded tolerance"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--backend", choices=("cpu", "metal"))
    args = parser.parse_args()
    if args.repeats < 1 or min(args.sizes) < 1:
        parser.error("sizes and repetitions must be positive")
    run(args.sizes, args.repeats, args.backend or ("metal" if metal_available() else "cpu"))


if __name__ == "__main__":
    main()
