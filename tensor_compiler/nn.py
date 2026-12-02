"""Small neural-network components whose arithmetic is entirely Tensor IR."""
from dataclasses import dataclass
from math import sqrt
from random import Random

from .tensor import Tensor
from .runtime import execute


class Linear:
    def __init__(self, in_features, out_features, *, rng=None, bias=True):
        if in_features <= 0 or out_features <= 0:
            raise ValueError("linear dimensions must be positive")
        rng = rng if rng is not None else Random()
        bound = 1/sqrt(in_features)
        self.weight = Tensor([rng.uniform(-bound, bound) for _ in range(in_features*out_features)],
                             shape=(in_features, out_features), requires_grad=True)
        self.bias = Tensor([0.0]*out_features, requires_grad=True) if bias else None

    def __call__(self, x):
        result = x @ self.weight
        return result if self.bias is None else result + self.bias

    def parameters(self):
        return (self.weight,) if self.bias is None else (self.weight, self.bias)


class LayerNorm:
    def __init__(self, features, eps=1e-5):
        if features <= 0 or eps <= 0:
            raise ValueError("features and epsilon must be positive")
        self.weight = Tensor([1.0]*features, requires_grad=True)
        self.bias = Tensor([0.0]*features, requires_grad=True)
        self.eps = eps

    def __call__(self, x):
        if not x.shape or x.shape[-1] != self.weight.size:
            raise ValueError("LayerNorm feature width does not match input")
        centered = x - x.mean(-1, keepdims=True)
        return centered / (centered.square().mean(-1, keepdims=True) + self.eps).sqrt() * self.weight + self.bias

    def parameters(self):
        return self.weight, self.bias


class GELU:
    def __call__(self, x):
        return x.gelu()


class MSELoss:
    def __call__(self, prediction, target):
        return (prediction - target).square().mean()


@dataclass(slots=True)
class AdamW:
    lr: float = 0.001
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.01
    _state: tuple = ()
    _step: int = 0

    def __post_init__(self):
        if not (self.lr > 0 and self.eps > 0 and self.weight_decay >= 0
                and 0 <= self.beta1 < 1 and 0 <= self.beta2 < 1):
            raise ValueError("invalid AdamW hyperparameters")

    def step(self, parameters, gradients=None, *, backend=None, observe=()):
        """Return new leaf parameters and execution metrics without mutating old graphs."""
        parameters = tuple(parameters)
        gradients = tuple(p.grad for p in parameters) if gradients is None else tuple(gradients)
        shapes = tuple(p.shape for p in parameters)
        if not parameters or len(gradients) != len(parameters) or any(
            g is None or g.shape != shape for g, shape in zip(gradients, shapes)
        ):
            raise ValueError("AdamW requires one shape-matched gradient per parameter")
        state = self._state or tuple((Tensor([0.0]*p.size, shape=p.shape),
                                      Tensor([0.0]*p.size, shape=p.shape)) for p in parameters)
        if tuple(m.shape for m, _ in state) != shapes:
            raise ValueError("AdamW parameter layout changed")
        step = self._step + 1
        correction1 = Tensor(1-self.beta1**step)
        correction2 = Tensor(1-self.beta2**step)
        roots = []
        for p, g, (m, v) in zip(parameters, gradients, state):
            g = g.detach()
            m = self.beta1*m + (1-self.beta1)*g
            v = self.beta2*v + (1-self.beta2)*g.square()
            normalized = (m / correction1) / ((v / correction2).sqrt() + self.eps)
            updated = p.detach()*(1-self.lr*self.weight_decay) - self.lr*normalized
            roots.extend((updated, m, v))
        fixed_roots = tuple(roots)
        observed = tuple(observe)
        execution = execute((*fixed_roots, *observed), backend=backend)
        values = iter(execution.values)
        next_parameters, next_state = [], []
        for shape in shapes:
            next_parameters.append(Tensor(next(values), shape=shape, requires_grad=True))
            next_state.append((Tensor(next(values), shape=shape), Tensor(next(values), shape=shape)))
        self._state, self._step = tuple(next_state), step
        return tuple(next_parameters), execution
