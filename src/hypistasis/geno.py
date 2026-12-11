import numpy as np

from ._typing import Geno, GenoLike, ToRng


def _as_tuple(value: int | tuple[int, ...]) -> tuple[int, ...]:
    return value if isinstance(value, tuple) else (value,)


def zero_geno(size: int, batch_shape: int | tuple[int, ...] = ()) -> Geno:
    return np.zeros((*_as_tuple(batch_shape), size), np.float64)


def random_geno(
    size: int,
    batch_shape: int | tuple[int, ...] = (),
    rng: ToRng = None,
) -> Geno:
    rng = np.random.default_rng(rng)
    return rng.random((*_as_tuple(batch_shape), size))


def validate_genos(genos: GenoLike) -> None:
    genos = np.asarray(genos, np.float64)
    if not ((genos >= 0.0) & (genos < 1.0)).all():
        raise ValueError("Genome must only contain values in [0.0, 1.0)")


def validate_geno(geno: GenoLike) -> None:
    geno = np.asarray(geno, np.float64)
    if geno.ndim != 1:
        raise ValueError(f"Genome must be 1D; received shape {geno.shape}")
    validate_genos(geno)


def as_valid_genos(genos: GenoLike) -> Geno:
    genos = np.asarray(genos, np.float64)
    validate_genos(genos)
    return genos


def as_valid_geno(geno: GenoLike) -> Geno:
    geno = np.asarray(geno, np.float64)
    validate_geno(geno)
    return geno
