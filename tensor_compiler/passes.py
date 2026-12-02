"""Graph rewriting and deterministic kernel scheduling."""
from array import array
from collections import defaultdict
from math import copysign, cos, exp, sin, sqrt, tanh
from struct import unpack
from .ir import Kernel, LoopNest, POINTWISE, Value, topo


def dce(roots):
    return topo(roots)


def _divide(x, y):
    if y:
        return x/y
    if x == 0 or x != x:
        return float("nan")
    return copysign(float("inf"), copysign(1, x)*copysign(1, y))


_FOLD = {
    "add": lambda x, y: x+y, "sub": lambda x, y: x-y,
    "mul": lambda x, y: x*y, "div": _divide, "neg": lambda x: -x,
    "sin": sin, "cos": cos, "exp": exp, "tanh": tanh, "sqrt": sqrt,
    "relu": lambda x: x if x > 0 else 0.0, "positive": lambda x: float(x > 0),
}


def _constant(value):
    return unpack("=f", value.attrs[0])[0] if value.op == "const" else None


def rewrite(roots, *, optimize=True):
    remap, unique = {}, {}
    for value in dce(roots):
        args = tuple(remap[x] for x in value.args)
        op, shape, attrs = value.op, value.shape, value.attrs
        new = value if args == value.args else Value(op, shape, args, attrs)
        if op == "stop":
            new = args[0]
        if optimize and op in POINTWISE:
            constants = tuple(map(_constant, args))
            if all(c is not None for c in constants):
                try:
                    result = _FOLD[op](*constants) if op in _FOLD else constants[0]
                except OverflowError:
                    result = float("inf")
                except ValueError:
                    result = float("nan")
                new = Value("const", shape, attrs=(array("f", [result]).tobytes(),))
            elif op in {"mul", "div", "add", "sub"}:
                for i, x in enumerate(args):
                    neutral = constants[1-i]
                    # IEEE signed zero makes addition of positive zero observable.
                    if x.shape == shape and (
                        (op == "mul" and neutral == 1) or
                        (op == "div" and i == 0 and neutral == 1) or
                        (op == "sub" and i == 0 and neutral == 0 and copysign(1, neutral) > 0) or
                        (op == "add" and neutral == 0 and copysign(1, neutral) < 0)
                    ):
                        new = x
                        break
        if optimize and new.op != "input":
            key = new.op, new.shape, new.args, new.attrs
            new = unique.setdefault(key, new)
        remap[value] = new
    return tuple(remap[root] for root in roots)


def schedule(roots, *, fuse=True):
    order = dce(roots)
    root_set = set(roots)
    users = defaultdict(set)
    for v in order:
        for a in v.args:
            users[a].add(v)

    # Grow groups backwards and only absorb producers whose users are all
    # already inside the group. This preserves materialization at branches.
    groups = {}
    for v in reversed(order):
        if v.op in {"input", "const"}:
            continue
        consumers = users[v]
        group = groups[next(iter(consumers))] if consumers else None
        can_fuse = (
            fuse and group is not None and v.shape == group[0].shape
            and v not in root_set and all(groups[u] is group for u in consumers)
            and group[0].op in POINTWISE
            and (v.op in POINTWISE or (
                v.op in {"matmul", "sum"}
                and all(member.op in POINTWISE for member in group)
            ))
        )
        if can_fuse:
            group.append(v)
        else:
            group = [v]
        groups[v] = group

    # Contracted groups have a DAG because producer absorption requires all
    # consumers in the target group. Schedule by readiness, using SSA order
    # as the tie breaker and fusing simultaneously ready pointwise siblings.
    positions = {v: i for i, v in enumerate(order)}
    bodies = {id(g): tuple(sorted(g, key=positions.__getitem__)) for g in groups.values()}
    dependencies = {}
    downstream = defaultdict(set)
    for key, body in bodies.items():
        deps = {id(groups[a]) for v in body for a in v.args if a in groups and id(groups[a]) != key}
        dependencies[key] = deps
        for dep in deps:
            downstream[dep].add(key)
    ready = {key for key, deps in dependencies.items() if not deps}
    kernels = []
    while ready:
        first = min(ready, key=lambda key: positions[bodies[key][0]])
        keys = [first]
        body = bodies[first]
        if fuse and all(v.op in POINTWISE for v in body):
            keys.extend(sorted(
                (key for key in ready - {first} if bodies[key][0].shape == body[0].shape
                 and all(v.op in POINTWISE for v in bodies[key])),
                key=lambda key: positions[bodies[key][0]]
            ))
            body = tuple(v for key in keys for v in bodies[key])
        members = set(body)
        inputs = tuple(dict.fromkeys(a for v in body for a in v.args if a not in members))
        outputs = tuple(v for v in body if v in root_set or users[v] - members)
        anchor = next((v for v in body if v.op in {"matmul", "sum"}), None)
        domain = LoopNest(
            body[0].shape,
            anchor.attrs[0] if anchor is not None and anchor.op == "sum" else (),
            (16, 16) if anchor is not None and anchor.op == "matmul" else (),
        )
        kernels.append(Kernel(domain, body, outputs, inputs))
        ready.difference_update(keys)
        for key in keys:
            for successor in downstream[key]:
                dependencies[successor].remove(key)
                if not dependencies[successor]:
                    ready.add(successor)
    if sum(len(k.body) for k in kernels) != len(groups):
        raise RuntimeError("cyclic kernel schedule")
    return tuple(kernels)
