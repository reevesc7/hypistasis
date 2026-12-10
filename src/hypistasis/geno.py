import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._types import ToRng


def random_geno(
    size: int,
    batch_shape: int | tuple[int, ...] = (),
    rng: ToRng = None,
) -> NDArray[np.float64]:
    rng = np.random.default_rng(rng)
    if not isinstance(batch_shape, tuple):
        batch_shape = batch_shape,
    return rng.random((*batch_shape, size))


def validate_genos(genos: ArrayLike) -> None:
    genos = np.asarray(genos)
    if not ((genos >= 0.0) & (genos < 1.0)).all():
        raise ValueError("Genome must only contain values in [0.0, 1.0)")


def validate_geno(geno: ArrayLike) -> None:
    geno = np.asarray(geno)
    if geno.ndim != 1:
        raise ValueError(f"Genome must be 1D; received shape {geno.shape}")
    validate_genos(geno)
