# Tensor Compiler

A float32 tensor compiler with lazy SSA graphs, higher-order reverse-mode differentiation, and native C++20 and Metal JIT backends. Core execution uses Python's standard library, Clang, and platform libraries. NumPy is optional for `.numpy()`. Pytest runs the test suite.

## Build and run

Use Python 3.10 or newer and Clang 17 or newer. On macOS, install the Xcode Command Line Tools. The Makefile builds both the C++20 and Objective-C++ bridges on macOS and the CPU bridge on Linux.

```sh
make
make test
python3 -m benchmarks.bench_matmul_fusion
python3 -m benchmarks.train_pinn
```

The Python runtime can also build the bridges on first use. Set `TC_CXX` to select its Clang executable. Execution defaults to Metal if it can initialize a device and CPU otherwise. Pass `backend="cpu"` or `backend="metal"` to select explicitly, or set `TC_BACKEND` for the library default. The benchmark scripts accept `--backend`, and their `--help` lists the workload options.

CPU code uses Clang float4 vectors. OpenMP is opt-in through `TC_OPENMP`. For example, with Homebrew's libomp and an Apple Silicon prefix:

```sh
export TC_OPENMP="-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -Wl,-rpath,/opt/homebrew/opt/libomp/lib -lomp"
export OMP_NUM_THREADS=4
```

With Clang and libomp configured on Linux, `TC_OPENMP=-fopenmp` is sufficient.

## Tensor API

```python
from tensor_compiler import Tensor, execute, grad

x = Tensor([[0.2, 0.4], [0.5, -0.1]], requires_grad=True)
w = Tensor([[0.3, 0.7], [-0.2, 0.1]], requires_grad=True)
loss = (x @ w + Tensor([0.1, -0.1])).gelu().square().mean()

dx = grad(loss, x)
d2x = grad(dx.sum(), x)   # Hessian-vector product with an all-ones vector
result = execute((loss, dx, d2x), backend="cpu")
print(result.values, result.stats)

loss.backward(backend="cpu")  # realizes loss and accumulated leaf gradients together
print(w.grad.realize("cpu"))
```

Use `requires_grad=True` on leaves you intend to differentiate. `grad` returns lazy tensors and accepts an explicit, shape-matched cotangent for vector outputs. `backward` accumulates differentiable gradients in each tracked leaf's `.grad`. Reset them by assigning `None`. `.realize()` returns a flat `array('f')`; `.numpy()` reconstructs the original shape and requires the optional NumPy package.

Supported operations include trailing-axis broadcasting, reshape, rank-2 transpose and matrix multiplication, sum and mean across selected axes, arithmetic, sine, cosine, exponential, tanh, square root, ReLU, and the tanh approximation to GELU. Storage is dense row-major float32. The ReLU derivative is zero at the origin. `nn` provides Linear, LayerNorm, GELU, MSELoss, and functional AdamW updates that return new parameter leaves.

## Compilation and verification

- The compiler walks reachable SSA values, folds constants, simplifies identities, and eliminates common subexpressions. Addition by positive zero stays explicit to preserve IEEE signed-zero behavior.
- The scheduler combines shape-compatible pointwise chains and independent pointwise groups. It can keep a matmul or reduction accumulator local while evaluating a pointwise write-back epilogue. `optimize=False` produces the unfused baseline.
- Metal matmul uses 16×16 threadgroup tiles with guarded boundary loads. Pointwise kernels use float4 loads and stores on contiguous spans, gathers for strided broadcasting, and a scalar tail. Reduction kernels sum in a fixed order.
- Each compiled plan uses a contiguous arena with 16-byte-aligned offsets and a free list for nonoverlapping live ranges. Repeated calls with the same graph structure and shapes reuse native kernels and arenas. Metal uses a shared MTLBuffer. Metal command buffers and encoders are created through the framework each dispatch.
- The first Metal realization of each plan checks every launched kernel against the corresponding C++ kernel with an absolute tolerance of `1e-4`. The reference gets the exact inputs seen by that kernel. Use `execute(..., verify=True)` for another check. The test suite also compares fused Metal outputs with the unfused CPU baseline, including a byte-for-byte basic matmul case and tolerance-based transcendental cases.
- Benchmark dispatch timings exclude JIT compilation, verification, input upload, and result materialization. Effective GB/s uses logical external kernel-buffer traffic. MatMul GFLOP/s uses `2mnk`. PINN timings include graph construction, dispatch, and parameter updates. The reported arena size covers the planned tensor arena and excludes the Metal verifier's CPU shadow, Python objects, and driver allocations.

The PINN benchmark solves a forced steady scalar Burgers equation on the unit square with zero Dirichlet boundary values. It differentiates the learned field twice with respect to coordinates and differentiates the residual loss with respect to the network parameters. It reports residual MSE and field RMSE against the manufactured solution.
