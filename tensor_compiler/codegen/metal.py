"""Metal compute source and launch geometry."""
from math import prod
from . import Emitter, vectorizable


PRELUDE = """#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
inline float4 splat(float x) { return float4(x); }
inline float tc_relu(float x) { return x > 0.0f ? x : 0.0f; }
inline float tc_positive(float x) { return x > 0.0f ? 1.0f : 0.0f; }
inline float4 tc_relu(float4 x) { return select(float4(0.0f), x, x > 0.0f); }
inline float4 tc_positive(float4 x) { return select(float4(0.0f), float4(1.0f), x > 0.0f); }
"""


def generate(kernel, buffers):
    emit = Emitter(kernel, buffers, metal=True)
    anchor = kernel.anchor
    size = prod(kernel.domain.shape)
    if anchor is not None and anchor.op == "matmul":
        a, b = anchor.args
        m, n = anchor.shape
        k = a.shape[1]
        a_load = emit.load(a, f"row * {k} + p + lx")
        b_load = emit.load(b, f"(p + ly) * {n} + col")
        return PRELUDE + f"""
kernel void tc_kernel(device float* arena [[buffer(0)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint2 local [[thread_position_in_threadgroup]]) {{
    threadgroup float As[16][16];
    threadgroup float Bs[16][16];
    const uint lx = local.x, ly = local.y;
    const size_t row = size_t(group.y) * 16 + ly, col = size_t(group.x) * 16 + lx;
    float acc = 0.0f;
    for (size_t p = 0; p < {k}; p += 16) {{
        As[ly][lx] = row < {m} && p+lx < {k} ? {a_load} : 0.0f;
        Bs[ly][lx] = col < {n} && p+ly < {k} ? {b_load} : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < 16 && p+q < {k}; ++q)
            acc = fma(As[ly][q], Bs[q][lx], acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (row < {m} && col < {n}) {{
        const size_t i = row * {n} + col;
        {emit.body(accumulator="acc")}
    }}
}}
""", (n, m)

    vector = vectorizable(kernel)
    if vector:
        work = f"""
    const size_t i = size_t(tid) * 4;
    if (i + 3 < {size}) {{
        {emit.body(vector=True)}
    }} else {{
        for (size_t j = i; j < {size}; ++j) {{
            const size_t i = j;
            {emit.body()}
        }}
    }}
"""
    else:
        body = emit.reduction() if anchor is not None else emit.body()
        work = f"const size_t i = tid;\nif (i < {size}) {{\n{body}\n}}"
    return PRELUDE + f"""
kernel void tc_kernel(device float* arena [[buffer(0)]], uint tid [[thread_position_in_grid]]) {{
    {work}
}}
""", ((size + 3)//4 if vector else size, 0)
