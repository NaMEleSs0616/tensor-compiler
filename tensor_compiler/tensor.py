"""Lazy float32 tensors and differentiable reverse-mode transformations."""
from array import array
from math import prod
from numbers import Real
from .ir import Value, broadcast, topo


def _flatten(data):
    if isinstance(data, Real):
        return (), [data]
    if hasattr(data, "tolist"):
        return _flatten(data.tolist())
    if isinstance(data, (bytes, str)):
        raise TypeError("expected numeric tensor data")
    children = [_flatten(child) for child in data]
    if not children:
        return (0,), []
    inner = children[0][0]
    if any(shape != inner for shape, _ in children):
        raise ValueError("ragged tensor data")
    return (len(children), *inner), [x for _, items in children for x in items]


class Tensor:
    __slots__ = ("_v", "requires_grad", "grad", "_parents")

    def __init__(self, data, *, shape=None, requires_grad=False):
        inferred, flat = _flatten(data)
        self.requires_grad = requires_grad
        self.grad = None
        self._parents = ()
        dims = _shape(getattr(data, "shape", inferred) if shape is None else shape)
        if prod(dims) != len(flat):
            raise ValueError("shape does not match data length")
        self._v = Value("input", dims, attrs=(array("f", flat).tobytes(),))

    @classmethod
    def _wrap(cls, value, requires_grad=False):
        result = object.__new__(cls)
        result._v, result.requires_grad, result.grad = value, requires_grad, None
        result._parents = ()
        return result

    @classmethod
    def full(cls, shape, value):
        return cls._wrap(Value("const", _shape(shape), attrs=(array("f", [value]).tobytes(),)))

    @property
    def shape(self):
        return self._v.shape

    @property
    def size(self):
        return self._v.size

    def _make(self, op, shape, *others, attrs=()):
        args = (self, *others)
        value = Value(op, shape, tuple(x._v for x in args), attrs)
        result = self._wrap(value, any(x.requires_grad for x in args))
        if result.requires_grad:
            result._parents = args
        return result

    def detach(self):
        # Stop gradients even when the source is an intermediate.
        return self._wrap(Value("stop", self.shape, (self._v,)))

    def _binary(self, op, other):
        other = as_tensor(other)
        return self._make(op, broadcast(self.shape, other.shape), other)

    def __add__(self, other): return self._binary("add", other)
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self._binary("sub", other)
    def __rsub__(self, other): return as_tensor(other) - self
    def __mul__(self, other): return self._binary("mul", other)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self._binary("div", other)
    def __rtruediv__(self, other): return as_tensor(other) / self
    def __neg__(self): return self._make("neg", self.shape)
    def sin(self): return self._make("sin", self.shape)
    def cos(self): return self._make("cos", self.shape)
    def exp(self): return self._make("exp", self.shape)
    def tanh(self): return self._make("tanh", self.shape)
    def sqrt(self): return self._make("sqrt", self.shape)
    def relu(self): return self._make("relu", self.shape)
    def square(self): return self * self

    def gelu(self):
        return 0.5 * self * (1 + (0.7978845608028654 * (self + 0.044715 * self.square() * self)).tanh())

    def reshape(self, *shape):
        shape = _shape(shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape)
        if prod(shape) != self.size:
            raise ValueError("reshape changes tensor size")
        return self if shape == self.shape else self._make("reshape", shape)

    def broadcast_to(self, shape):
        shape = _shape(shape)
        if broadcast(self.shape, shape) != shape:
            raise ValueError("invalid broadcast target")
        return self if shape == self.shape else self._make("broadcast", shape)

    def transpose(self):
        if len(self.shape) != 2:
            raise ValueError("transpose requires a matrix")
        return self._make("transpose", self.shape[::-1])

    @property
    def T(self):
        return self.transpose()

    def __matmul__(self, rhs):
        rhs = as_tensor(rhs)
        if len(self.shape) != 2 or len(rhs.shape) != 2 or self.shape[1] != rhs.shape[0]:
            raise ValueError("matmul requires compatible rank-2 operands")
        return self._make("matmul", (self.shape[0], rhs.shape[1]), rhs)

    def sum(self, axis=None, keepdims=False):
        rank = len(self.shape)
        axes = tuple(range(rank)) if axis is None else ((axis,) if isinstance(axis, int) else tuple(axis))
        axes = tuple(x + rank if x < 0 else x for x in axes)
        if len(set(axes)) != len(axes) or any(x < 0 or x >= rank for x in axes):
            raise ValueError("invalid reduction axes")
        if not axes:
            return self
        axes = tuple(sorted(axes))
        shape = tuple(1 if i in axes else d for i, d in enumerate(self.shape) if keepdims or i not in axes)
        return self._make("sum", shape, attrs=(axes, bool(keepdims)))

    def mean(self, axis=None, keepdims=False):
        total = self.sum(axis, keepdims)
        if self is total:
            return self
        count = prod(self.shape[i] for i in total._v.attrs[0])
        return total / count

    def realize(self, backend=None, *, optimize=True):
        from .runtime import execute
        return execute((self,), backend=backend, optimize=optimize).values[0]

    def numpy(self, backend=None, *, optimize=True):
        import numpy as np
        return np.asarray(self.realize(backend, optimize=optimize), dtype=np.float32).reshape(self.shape)

    def item(self, backend=None):
        if self.size != 1:
            raise ValueError("item requires one element")
        return self.realize(backend)[0]

    def backward(self, gradient=None, *, backend=None, optimize=True):
        from .runtime import execute
        order = _tracked(self)
        leaves = tuple(t for t in order if t.requires_grad and t._v.op == "input")
        gradients = grad(self, leaves, gradient)
        accumulated = tuple(g if t.grad is None else t.grad + g for t, g in zip(leaves, gradients))
        result = execute((self, *accumulated), backend=backend, optimize=optimize)
        for t, g in zip(leaves, accumulated):
            t.grad = g
        return result


def _shape(shape):
    dims = tuple(shape)
    if any(type(x) is not int or x < 0 for x in dims):
        raise ValueError("shape dimensions must be nonnegative integers")
    return dims


def as_tensor(value):
    if isinstance(value, Tensor):
        return value
    return Tensor.full((), value) if isinstance(value, Real) else Tensor(value)


def _tracked(output):
    values = {}
    stack = [output]
    while stack:
        t = stack.pop()
        if t._v in values:
            continue
        values[t._v] = t
        stack.extend(t._parents)
    # Compiler-only paths across a detach aren't present in values.
    return [values[v] for v in topo((output._v,)) if v in values]


def _unbroadcast(g, shape):
    leading = len(g.shape) - len(shape)
    axes = tuple(range(leading)) + tuple(leading+i for i, d in enumerate(shape)
                                          if d == 1 and g.shape[leading+i] != 1)
    return g.sum(axes, keepdims=True).reshape(shape)


def _vjp(t, g):
    op = t._v.op
    x, *rest = t._parents
    if op in {"add", "sub", "mul", "div"}:
        y = rest[0]
        if op == "add": gx, gy = g, g
        elif op == "sub": gx, gy = g, -g
        elif op == "mul": gx, gy = g*y, g*x
        else: gx, gy = g/y, -g*x/y.square()
        return _unbroadcast(gx, x.shape), _unbroadcast(gy, y.shape)
    if op == "matmul": return g @ rest[0].T, x.T @ g
    if op == "transpose": return (g.T,)
    if op == "reshape": return (g.reshape(x.shape),)
    if op == "broadcast": return (_unbroadcast(g, x.shape),)
    if op == "sum":
        axes = t._v.attrs[0]
        shape = tuple(1 if i in axes else d for i, d in enumerate(x.shape))
        return (g.reshape(shape).broadcast_to(x.shape),)
    if op == "neg": return (-g,)
    if op == "sin": return (g*x.cos(),)
    if op == "cos": return (-g*x.sin(),)
    if op == "exp": return (g*t,)
    if op == "tanh": return (g*(1-t.square()),)
    if op == "sqrt": return (g/(2*t),)
    if op == "relu": return (g*x._make("positive", x.shape),)
    if op == "positive": return (Tensor.full(x.shape, 0),)
    raise RuntimeError(f"missing derivative for {op}")


def grad(output, inputs, gradient=None):
    """Build a VJP graph. A missing cotangent is valid for single-element outputs."""
    single = isinstance(inputs, Tensor)
    inputs = (inputs,) if single else tuple(inputs)
    if gradient is None and output.size != 1:
        raise ValueError("non-scalar output requires an explicit cotangent")
    seed = Tensor.full(output.shape, 1) if gradient is None else as_tensor(gradient)
    if seed.shape != output.shape:
        raise ValueError("cotangent shape differs from output")
    gradients = {output._v: seed}
    targets = {x._v for x in inputs}
    for t in reversed(_tracked(output)):
        if t._v not in gradients or not t._parents:
            continue
        for parent, contribution in zip(t._parents, _vjp(t, gradients[t._v])):
            if not parent.requires_grad and parent._v not in targets:
                continue
            previous = gradients.get(parent._v)
            gradients[parent._v] = contribution if previous is None else previous + contribution
    result = tuple(gradients.get(t._v, Tensor.full(t.shape, 0)) for t in inputs)
    return result[0] if single else result
