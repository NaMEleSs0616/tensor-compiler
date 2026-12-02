import math
from random import Random
from struct import pack

import pytest

from tensor_compiler import Tensor, execute, metal_available
from tensor_compiler.codegen import cpp, metal
from tensor_compiler.ir import topo
from tensor_compiler.passes import dce, rewrite, schedule
from tensor_compiler.runtime.allocator import plan


def compile_graph(*tensors):
    roots = rewrite(tuple(t._v for t in tensors))
    kernels = schedule(roots)
    return roots, kernels, plan(kernels, roots)


def test_dce_folding_algebra_and_cse():
    x = Tensor([1, 2, 3])
    dead = x.exp()
    one = Tensor.full((), .5) + .5
    y = (x * one).sin() + (x - 0).sin()
    roots, kernels, _ = compile_graph(y)
    assert dead._v not in dce((y._v,))
    assert len(topo(roots)) == 3
    assert roots[0].args[0] is roots[0].args[1]
    assert len(kernels) == 1
    assert y.realize("cpu").tolist() == pytest.approx([2*math.sin(j) for j in (1, 2, 3)])


def test_vertical_and_horizontal_vector_fusion_with_tail():
    x = Tensor(list(range(7)))
    a, b = (x + 2).sin().cos(), (x * .5).exp().relu()
    roots, kernels, layout = compile_graph(a, b)
    assert len(kernels) == 1
    assert set(kernels[0].outputs) == set(roots)
    source, geometry = metal.generate(kernels[0], layout.buffers)
    assert "reinterpret_cast<device float4*>" in source
    assert geometry == (2, 0)
    assert "load4" in cpp.generate(kernels[0], layout.buffers)
    result = execute((a, b), backend="cpu")
    baseline = execute((a, b), backend="cpu", optimize=False)
    assert (result.stats.launches, baseline.stats.launches) == (1, 6)
    assert [v.tobytes() for v in result.values] == [v.tobytes() for v in baseline.values]


def matmul_problem(m=19, k=21, n=17):
    rng = Random(17)
    def tensor(shape):
        rows, cols = shape
        return Tensor([rng.uniform(-.3, .3) for _ in range(rows*cols)], shape=shape)
    return tensor((m, k)) @ tensor((k, n)) + tensor((1, n))


def test_tiled_matmul_gelu_and_reduction_epilogue():
    out = matmul_problem().gelu()
    _, kernels, layout = compile_graph(out)
    assert len(kernels) == 1
    src, geometry = metal.generate(kernels[0], layout.buffers)
    assert geometry == (17, 19)
    for declaration in ("threadgroup float As[16][16]", "threadgroup float Bs[16][16]",
                        "threadgroup_barrier", "tanh(", "float v0 = acc;"):
        assert declaration in src
    x = Tensor([[1, 2], [3, 4]])
    y = (x.sum(0)+1).relu()
    _, reductions, _ = compile_graph(y)
    assert len(reductions) == 1 and reductions[0].anchor.op == "sum"
    assert y.realize("cpu").tolist() == [5, 7]
    fused = execute((out,), backend="cpu")
    unfused = execute((out,), backend="cpu", optimize=False)
    assert fused.stats.launches == 1 < unfused.stats.launches
    assert fused.stats.arena_bytes < unfused.stats.arena_bytes
    assert fused.values[0].tobytes() == unfused.values[0].tobytes()


def test_arena_reuses_nonoverlapping_intervals_and_preserves_roots():
    x = Tensor([1, 2, 3, 4])
    a = x + 1
    b = a * 2
    c = b - 3
    d = c + 4
    roots = rewrite((d._v,), optimize=False)
    kernels = schedule(roots, fuse=False)
    layout = plan(kernels, roots)
    assert layout.buffers[x._v].offset == layout.buffers[b._v].offset
    assert layout.buffers[a._v].offset == layout.buffers[c._v].offset
    assert layout.capacity == 8
    assert execute((x, a, d), backend="cpu", optimize=False).values[-1].tolist() == [5, 7, 9, 11]


def test_signed_zero_and_ieee_exceptional_values():
    x = Tensor([-0.0, 0.0, math.nan, math.inf, -math.inf])
    added = (x + 0).realize("cpu")
    multiplied = (x * 1).realize("cpu")
    assert pack("=f", added[0]) == pack("=f", 0)
    assert pack("=f", multiplied[0]) == pack("=f", -0.0)
    assert math.isnan(multiplied[2]) and multiplied[3] == math.inf and multiplied[4] == -math.inf


@pytest.mark.skipif(not metal_available(), reason="no usable Metal device")
@pytest.mark.parametrize("kind", ["exact_matmul", "gelu", "vector", "reduction", "backward"])
def test_fused_metal_vs_unfused_cpu(kind):
    x = Tensor([-.3, .2, -.1, .4, .8, -.5, .6], requires_grad=True)
    if kind == "exact_matmul":
        roots = (matmul_problem().relu(),)
    elif kind == "gelu":
        roots = (matmul_problem().gelu(),)
    elif kind == "vector":
        roots = ((x+1).cos().exp(), (x*2).sin())
    elif kind == "reduction":
        roots = ((x.reshape(1, 7).sum(1)+2).relu(),)
    else:
        roots = (x.gelu().sum(),)
        from tensor_compiler import grad
        roots = (*roots, grad(roots[0], x))
    reference = execute(roots, backend="cpu", optimize=False)
    fused = execute(roots, backend="metal", verify=True)
    assert fused.stats.verified_kernels == fused.stats.launches > 0
    for expected, actual in zip(reference.values, fused.values):
        if kind == "exact_matmul":
            assert actual.tobytes() == expected.tobytes()
        else:
            assert actual.tolist() == pytest.approx(expected.tolist(), abs=1e-4, rel=0)
