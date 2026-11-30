import numpy as np
import pytest
from hypistasis.dedup import freeze


def test_freeze() -> None:
    assert freeze([1, 2]) != freeze([2, 1])
    assert freeze((1,)) != freeze((1.0,)) != freeze((True,))
    assert freeze({"a": 1, "b": 2}) == freeze({"b": 2, "a": 1})
    assert freeze(float("nan")) == freeze(float("nan"))
    assert freeze(np.arange(6).reshape(2, 3)) != freeze(np.arange(6).reshape(3, 2))
    assert freeze(np.arange(6)) != freeze(np.arange(6, dtype=np.int32))  # dtype matters
    a = []
    a.append(a)
    with pytest.raises(ValueError):
        freeze(a)
