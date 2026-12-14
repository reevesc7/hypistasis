"""Deduplication and canonical hashing utils for phenotype and container structures."""


from collections.abc import Hashable, Mapping, Set as AbstractSet
from functools import singledispatch

import numpy as np


ATOMIC_TYPES = frozenset({str, int, float, bool, bytes, complex, type(None)})


def enter_container(obj, path: frozenset[int]) -> frozenset[int]:
    """Record container identity along the active traversal path to detect cycles."""
    obj_id = id(obj)
    if obj_id in path:
        raise ValueError("Cannot freeze cyclic structure; "
            f"{type(obj).__name__!r} contains itself")
    return path | {obj_id}


@singledispatch
def freeze(obj, path: frozenset[int] = frozenset()) -> Hashable:
    """Convert a value into a canonical hashable representation for deduplication."""
    if type(obj) in ATOMIC_TYPES:
        if obj != obj:
            return type(obj), "nan"
        return type(obj), obj
    if isinstance(obj, Mapping):
        path = enter_container(obj, path)
        return type(obj), frozenset(
            (freeze(key, path), freeze(value, path))
            for key, value in obj.items()
        )
    if isinstance(obj, AbstractSet):
        path = enter_container(obj, path)
        return type(obj), frozenset(freeze(el, path) for el in obj)
    if isinstance(obj, (list, tuple)):
        path = enter_container(obj, path)
        return type(obj), tuple(freeze(el, path) for el in obj)
    if isinstance(obj, (bytearray, memoryview)):
        return type(obj), bytes(obj)
    try:
        hash(obj)
    except TypeError:
        raise TypeError(f"Cannot freeze unhashable {type(obj).__name__!r}") from None
    return type(obj), obj


@freeze.register(np.ndarray)
def _(obj: np.ndarray, path: frozenset[int] = frozenset()) -> Hashable:
    if obj.dtype.hasobject:
        path = enter_container(obj, path)
        return type(obj), obj.dtype, obj.shape, freeze(obj.tolist(), path)
    return type(obj), obj.dtype, obj.shape, obj.tobytes()


@freeze.register(np.generic)
def _(obj: np.generic, _path: frozenset[int] = frozenset()) -> Hashable:
    if obj.dtype.kind in "fc":
        item = obj.item()
        if item != item:
            return type(obj), "nan"
        return type(obj), item
    return type(obj), obj.dtype, obj.tobytes()
