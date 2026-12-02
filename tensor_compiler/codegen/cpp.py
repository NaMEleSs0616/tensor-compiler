"""C++20 kernels with explicit four-lane SIMD and optional OpenMP."""
from math import prod
from . import Emitter, vectorizable


PRELUDE = """#include <cmath>
#include <cstddef>
#include <cstring>
using std::size_t;
using float4 = float __attribute__((ext_vector_type(4)));
inline float4 splat(float x) { return {x, x, x, x}; }
inline float4 load4(const float* p) { float4 x; std::memcpy(&x, p, sizeof x); return x; }
inline void store4(float* p, float4 x) { std::memcpy(p, &x, sizeof x); }
inline float tc_relu(float x) { return x > 0.0f ? x : 0.0f; }
inline float tc_positive(float x) { return x > 0.0f ? 1.0f : 0.0f; }
"""
for name in ("sin", "cos", "exp", "tanh", "sqrt"):
    PRELUDE += f"inline float tc_{name}(float x) {{ return std::{name}(x); }}\n"
for name in ("relu", "positive", "sin", "cos", "exp", "tanh", "sqrt"):
    PRELUDE += (
        f"inline float4 tc_{name}(float4 x) {{ return "
        f"{{tc_{name}(x[0]), tc_{name}(x[1]), tc_{name}(x[2]), tc_{name}(x[3])}}; }}\n"
    )


def generate(kernel, buffers):
    emit = Emitter(kernel, buffers, metal=False)
    anchor = kernel.anchor
    size = prod(kernel.domain.shape)
    omp = "#ifdef _OPENMP\n#pragma omp parallel for schedule(static)\n#endif"
    if anchor is not None and anchor.op == "matmul":
        a, b = anchor.args
        n = anchor.shape[1]
        k = a.shape[1]
        bound = n - n % 4
        # Four adjacent output columns share A and load a contiguous B span.
        a_load = emit.load(a, f"row * {k} + q")
        b_load = emit.load(b, f"q * {n} + col")
        b_vector = (f"splat({b_load})" if b.op == "const" else
                    f"load4(arena + {buffers[b].offset} + q * {n} + col)")
        rows = anchor.shape[0]
        body = f"""
{omp}
for (size_t row = 0; row < {rows}; ++row) {{
    for (size_t col = 0; col < {bound}; col += 4) {{
        const size_t i = row * {n} + col;
        float4 acc = splat(0.0f);
        for (size_t q = 0; q < {k}; ++q)
            acc = __builtin_elementwise_fma(splat({a_load}), {b_vector}, acc);
        {emit.body(vector=True, accumulator="acc")}
    }}
    for (size_t col = {bound}; col < {n}; ++col) {{
        const size_t i = row * {n} + col;
        float acc = 0.0f;
        for (size_t q = 0; q < {k}; ++q)
            acc = std::fma({a_load}, {b_load}, acc);
        {emit.body(accumulator="acc")}
    }}
}}
"""
    elif vectorizable(kernel):
        bound = size - size % 4
        body = f"""
{omp}
for (size_t i = 0; i < {bound}; i += 4) {{
    {emit.body(vector=True)}
}}
for (size_t i = {bound}; i < {size}; ++i) {{
    {emit.body()}
}}
"""
    else:
        work = emit.reduction() if anchor is not None else emit.body()
        body = f"{omp}\nfor (size_t i = 0; i < {size}; ++i) {{\n{work}\n}}"
    return PRELUDE + f'extern "C" void kernel(float* arena) {{\n{body}\n}}\n'
