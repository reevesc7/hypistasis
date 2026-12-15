# hypistasis - Conditional search spaces for evolutionary optimization
# Copyright (C) 2026  Chris Reeves
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this program.
# If not, see <https://www.gnu.org/licenses/>.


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
