import numpy as np
import pytest

from hypistasis._typing import (
    as_valid_geno,
    as_valid_genos,
    validate_geno,
    validate_genos,
)
from hypistasis.geno import random_geno, zero_geno


def test_zero_geno():
    z = zero_geno(4, batch_shape=(2, 3))
    assert z.shape == (2, 3, 4)
    assert np.all(z == 0.0)


def test_random_geno():
    r1 = random_geno(5, rng=123)
    r2 = random_geno(5, rng=123)
    assert r1.shape == (5,)
    assert np.array_equal(r1, r2)
    validate_geno(r1)
    assert as_valid_geno(r1).shape == (5,)

def test_random_geno_batch():
    batch = random_geno(3, batch_shape=4, rng=99)
    validate_genos(batch)
    assert as_valid_genos(batch).shape == (4, 3)


def test_validation():
    batch = random_geno(3, batch_shape=4, rng=504)
    with pytest.raises(ValueError, match="1D"):
        validate_geno(batch)
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\)"):
        validate_geno(np.array([0.2, 1.0]))
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\)"):
        validate_genos(np.array([-0.01, 0.5]))
