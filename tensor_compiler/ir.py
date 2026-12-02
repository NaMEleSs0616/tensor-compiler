"""Identity-based SSA values. Every operation defines one immutable value."""
from dataclasses import dataclass
from math import prod


def strides(shape):
    return tuple(prod(shape[i+1:]) for i in range(len(shape)))


def broadcast(*shapes):
    rank = max(map(len, shapes), default=0)
    result = [1] * rank
    for shape in shapes:
        for i, dim in enumerate(shape, rank-len(shape)):
            if result[i] == 1:
                result[i] = dim
            elif dim not in (1, result[i]):
                raise ValueError(f"incompatible shapes: {shapes}")
    return tuple(result)


@dataclass(frozen=True, eq=False, slots=True)
class Value:
    op: str
    shape: tuple
    args: tuple = ()
    attrs: tuple = ()

    @property
    def size(self):
        return prod(self.shape)


def topo(roots):
    """Iterative postorder handles graphs larger than Python's recursion limit."""
    seen = set()
    order = []
    for root in roots:
        stack = [(root, False)]
        while stack:
            value, expanded = stack.pop()
            if value in seen:
                continue
            if expanded:
                seen.add(value)
                order.append(value)
            else:
                stack.append((value, True))
                stack.extend((arg, False) for arg in reversed(value.args))
    return order


POINTWISE = frozenset({"add", "sub", "mul", "div", "neg", "sin", "cos",
                       "exp", "tanh", "sqrt", "relu", "positive", "broadcast", "reshape"})


@dataclass(frozen=True, slots=True)
class LoopNest:
    shape: tuple
    reduced_axes: tuple = ()
    tile: tuple = ()


@dataclass(frozen=True, slots=True)
class Kernel:
    domain: LoopNest
    body: tuple
    outputs: tuple
    inputs: tuple

    @property
    def anchor(self):
        return next((v for v in self.body if v.op in {"matmul", "sum"}), None)


@dataclass(frozen=True, slots=True)
class Buffer:
    offset: int  # float elements
    length: int
