import math

import numpy as np
import pytest

from hypistasis.dedup import freeze


def test_freeze_primitives_and_nans():
    assert freeze(42) == (int, 42)
    assert freeze("abc") == (str, "abc")
    assert freeze(True) == (bool, True)
    assert freeze(None) == (type(None), None)
    assert freeze(b"raw") == (bytes, b"raw")
    assert freeze(1 + 2j) == (complex, 1 + 2j)
    assert freeze(float("nan")) == (float, "nan")
    assert hash(freeze(float("nan"))) is not None


def test_freeze_containers():
    assert freeze(bytearray(b"abc")) == (bytearray, b"abc")
    mv = memoryview(b"abc")
    assert freeze(mv) == (memoryview, b"abc")


def test_freeze_order_independence():
    dict_a = {"x": [1, 2], "y": {"nested": True}}
    dict_b = {"y": {"nested": True}, "x": [1, 2]}
    assert freeze(dict_a) == freeze(dict_b)
    assert freeze({1, 2, 3}) == freeze({3, 2, 1})
    assert freeze([1, 2]) != freeze((1, 2))
    assert freeze(bytearray(b"abc")) != freeze(bytearray(b"cba"))


def test_freeze_numpy_arrays():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    f1 = freeze(arr)
    f2 = freeze(arr.copy())
    assert f1 == f2
    assert hash(f1) == hash(f2)
    obj_arr = np.empty(2, dtype=object)
    obj_arr[0] = {"k": 1}
    obj_arr[1] = [10, 20]
    assert hash(freeze(obj_arr)) is not None
    assert freeze(np.arange(6).reshape(2, 3)) != freeze(np.arange(6).reshape(3, 2))
    assert freeze(np.arange(6)) != freeze(np.arange(6, dtype=np.int32))  # dtype matters


def test_freeze_numpy_scalars():
    nan_scalar = np.float64(math.nan)
    assert freeze(nan_scalar) == (np.float64, "nan")
    int_scalar = np.int32(7)
    assert freeze(int_scalar) == (np.int32, np.dtype("int32"), int_scalar.tobytes())


def test_freeze_rejects_cycles():
    cyclic_list: list = []
    cyclic_list.append(cyclic_list)
    with pytest.raises(ValueError, match="cyclic structure"):
        freeze(cyclic_list)
    cyclic_dict: dict = {}
    cyclic_dict["self"] = cyclic_dict
    with pytest.raises(ValueError, match="cyclic structure"):
        freeze(cyclic_dict)


def test_freeze_rejects_unhashable():
    class CustomUnhashable:
        __hash__ = None
    with pytest.raises(TypeError, match="unhashable"):
        freeze(CustomUnhashable())
