"""Aligned interval allocation for one contiguous reusable float32 arena."""
from collections import defaultdict
from dataclasses import dataclass
from ..ir import Buffer


class FreeList:
    def __init__(self):
        self.blocks = []
        self.capacity = 0

    def allocate(self, length):
        aligned = max(4, (length + 3) & ~3)
        candidates = [(n, i) for i, (_, n) in enumerate(self.blocks) if n >= aligned]
        if candidates:
            _, i = min(candidates)
            offset, n = self.blocks.pop(i)
            if n > aligned:
                self.blocks.insert(i, (offset+aligned, n-aligned))
        else:
            offset = self.capacity
            self.capacity += aligned
        return Buffer(offset, length)

    def release(self, buffer):
        n = max(4, (buffer.length + 3) & ~3)
        blocks = sorted([*self.blocks, (buffer.offset, n)])
        self.blocks = []
        for offset, size in blocks:
            if self.blocks and sum(self.blocks[-1]) == offset:
                start, old_size = self.blocks.pop()
                self.blocks.append((start, old_size+size))
            else:
                self.blocks.append((offset, size))


@dataclass(slots=True)
class Layout:
    buffers: dict
    capacity: int


def plan(kernels, roots):
    sources = tuple(dict.fromkeys(v for v in (*roots, *(x for k in kernels for x in k.inputs))
                                  if v.op == "input"))
    final = len(kernels)
    death = {v: final for v in roots}
    for i in range(final-1, -1, -1):
        for v in kernels[i].inputs:
            if v.op != "const":
                death.setdefault(v, i)
    expires = defaultdict(list)
    for v, i in death.items():
        expires[i].append(v)
    allocator = FreeList()
    buffers = {v: allocator.allocate(v.size) for v in sources}
    for i, kernel in enumerate(kernels):
        # Inputs and outputs overlap in time, even on their last use.
        for v in kernel.outputs:
            buffers[v] = allocator.allocate(v.size)
        for v in expires[i]:
            allocator.release(buffers[v])
    return Layout(buffers, max(4, allocator.capacity))
