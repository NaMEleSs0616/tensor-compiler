import math

import pytest

from tensor_compiler import Tensor, execute, grad
from tensor_compiler.nn import AdamW, GELU, LayerNorm, Linear, MSELoss


def check_vjp(fn, values, shapes, *, tol=0.002):
    def build(arguments, tracked=False):
        return tuple(Tensor(data, shape=shape, requires_grad=tracked)
                     for data, shape in zip(arguments, shapes))

    inputs = build(values, True)
    objective = fn(*inputs).sum()
    analytical = execute(grad(objective, inputs), backend="cpu").values
    step = 0.002
    for i, g in enumerate(analytical):
        for j, value in enumerate(g):
            samples = []
            for sign in (-1, 1):
                adjusted = [list(x) for x in values]
                adjusted[i][j] += sign*step
                samples.append(fn(*build(adjusted)).sum().item("cpu"))
            numerical = (samples[1]-samples[0])/(2*step)
            assert value == pytest.approx(numerical, abs=tol, rel=tol)


@pytest.mark.parametrize("fn", [
    lambda a, b: a+b,
    lambda a, b: a-b,
    lambda a, b: a*b,
    lambda a, b: a/b,
])
def test_broadcast_binary(fn):
    check_vjp(fn, ([.2, -.4, .7, .3, -.3, .1], [1.1, 1.5, .8]), ((2, 3), (3,)))


@pytest.mark.parametrize("fn", [
    lambda x: -x, Tensor.sin, Tensor.cos, Tensor.exp, Tensor.tanh, Tensor.relu,
    Tensor.gelu, lambda x: (x+1).sqrt(),
])
def test_unary(fn):
    check_vjp(fn, ([-.7, .2, -.3, .5, -.1, .4, .8],), ((7,),))


def test_matmul_and_fused_epilogue():
    check_vjp(lambda x, w, b: GELU()(x @ w + b),
              ([.1, -.2, .3, .4, -.3, .1], [.4, .3, .6, -.5, .3, -.2], [.1, .2]),
              ((2, 3), (3, 2), (2,)))


def test_shape_operations_and_reductions():
    def fn(x):
        return (x.reshape(2, 3).T.reshape(1, 3, 2)
                .broadcast_to((4, 3, 2)).mean((0, -1), keepdims=True).square())

    check_vjp(fn, ([.1, -.2, .3, .4, -.3, .1],), ((6,),))
    x = Tensor(list(range(24)), shape=(2, 3, 4))
    assert x.sum((0, 2)).realize("cpu").tolist() == [60, 92, 124]
    assert x.mean(-1, keepdims=True).shape == (2, 3, 1)


def test_second_and_third_derivatives():
    x = Tensor(.7, requires_grad=True)
    y = x*x*x + x.sin()
    dx = grad(y, x)
    dxx = grad(dx, x)
    dxxx = grad(dxx, x)
    assert dx.item("cpu") == pytest.approx(3*.7**2+math.cos(.7))
    assert dxx.item("cpu") == pytest.approx(6*.7-math.sin(.7))
    assert dxxx.item("cpu") == pytest.approx(6-math.cos(.7))
    h = .004
    def first_at(value):
        t = Tensor(value, requires_grad=True)
        return grad(t*t*t + t.sin(), t).item("cpu")
    assert dxx.item("cpu") == pytest.approx((first_at(.7+h)-first_at(.7-h))/(2*h), abs=1e-4)


def test_backward_accumulation_and_detach():
    x = Tensor([1, 2], requires_grad=True)
    y = (x.square() * x.detach()).sum()
    result = y.backward(backend="cpu")
    assert [v.tolist() for v in result.values] == [[9], [2, 8]]
    assert x.grad.realize("cpu").tolist() == [2, 8]
    assert grad(x.grad.sum(), x).realize("cpu").tolist() == [2, 4]
    y.backward(backend="cpu")
    assert x.grad.realize("cpu").tolist() == [4, 16]


def test_cotangents_disconnected_and_relu_second_derivative():
    x = Tensor([-1, 0, 2], requires_grad=True)
    y = Tensor(3, requires_grad=True)
    with pytest.raises(ValueError):
        grad(x.relu(), x)
    with pytest.raises(ValueError):
        grad(x.relu(), x, Tensor(3))
    g, disconnected = grad(x.relu(), (x, y), Tensor([1, 2, 3]))
    assert g.realize("cpu").tolist() == [0, 0, 3]
    assert disconnected.item("cpu") == 0
    assert grad(g.sum(), x).realize("cpu").tolist() == [0, 0, 0]


def test_empty_shapes_and_domains():
    x = Tensor([], shape=(2, 0), requires_grad=True)
    w = Tensor([], shape=(0, 3), requires_grad=True)
    assert (x @ w).realize("cpu").tolist() == [0]*6
    assert x.sum(-1).realize("cpu").tolist() == [0, 0]
    assert (x + Tensor([1])).realize("cpu").tolist() == []
    assert grad((x@w).sum(), w).realize("cpu").tolist() == []


def test_nn_and_adamw():
    layer = Linear(2, 3)
    norm = LayerNorm(3)
    x = Tensor([[1, 2], [4, -1]])
    target = Tensor([[.5, .5, .5], [.5, .5, .5]])
    loss = MSELoss()(GELU()(norm(layer(x))), target)
    params = (*layer.parameters(), *norm.parameters())
    new, result = AdamW(lr=.01).step(params, grad(loss, params), backend="cpu", observe=(loss,))
    assert result.values[-1][0] > 0
    assert tuple(p.shape for p in new) == tuple(p.shape for p in params)
    p = Tensor(2, requires_grad=True)
    opt = AdamW(lr=.1, weight_decay=.1)
    updated, _ = opt.step((p,), (Tensor(3),), backend="cpu")
    assert updated[0].item("cpu") == pytest.approx(1.88)
    assert p.item("cpu") == 2
