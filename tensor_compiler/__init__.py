"""A lazy float32 tensor compiler for Clang and Apple Metal."""
from .tensor import Tensor, grad
from .runtime import execute, metal_available

__all__ = ["Tensor", "grad", "execute", "metal_available"]
