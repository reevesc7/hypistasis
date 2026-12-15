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


"""Genome array construction, validation, and coercion helpers."""


import numpy as np

from ._typing import Geno, GenoLike, ToRng


def _as_tuple(value: int | tuple[int, ...]) -> tuple[int, ...]:
    return value if isinstance(value, tuple) else (value,)


def zero_geno(size: int, batch_shape: int | tuple[int, ...] = ()) -> Geno:
    """Create a zero-filled `float64` genome array of shape (*batch_shape, size)."""
    return np.zeros((*_as_tuple(batch_shape), size), np.float64)


def random_geno(
    size: int,
    batch_shape: int | tuple[int, ...] = (),
    rng: ToRng = None,
) -> Geno:
    """Sample uniform ``[0.0, 1.0)`` `float64` genomes, shape `(*batch_shape, size)`."""
    rng = np.random.default_rng(rng)
    return rng.random((*_as_tuple(batch_shape), size))


def validate_genos(genos: GenoLike) -> None:
    """Validate that all entries in `genos` lie within ``[0.0, 1.0)``."""
    genos = np.asarray(genos, np.float64)
    if not ((genos >= 0.0) & (genos < 1.0)).all():
        raise ValueError("Genome must only contain values in [0.0, 1.0)")


def validate_geno(geno: GenoLike) -> None:
    """Validate that `geno` is a 1D array with entries in ``[0.0, 1.0)``."""
    geno = np.asarray(geno, np.float64)
    if geno.ndim != 1:
        raise ValueError(f"Genome must be 1D; received shape {geno.shape}")
    validate_genos(geno)


def as_valid_genos(genos: GenoLike) -> Geno:
    """Convert `genos` to a `float64` array and validate its entry bounds."""
    genos = np.asarray(genos, np.float64)
    validate_genos(genos)
    return genos


def as_valid_geno(geno: GenoLike) -> Geno:
    """Convert `geno` to a `float64` array and validate it is 1D in ``[0.0, 1.0)."""
    geno = np.asarray(geno, np.float64)
    validate_geno(geno)
    return geno
