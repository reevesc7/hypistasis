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

from ._typing import Geno, ToRng, as_rng, as_int_tuple


def zero_geno(size: int, batch_shape: int | tuple[int, ...] = ()) -> Geno:
    """Create a zero-filled `float64` genome array of shape (*batch_shape, size)."""
    return np.zeros((*as_int_tuple(batch_shape), size), np.float64)


def random_geno(
    size: int,
    batch_shape: int | tuple[int, ...] = (),
    rng: ToRng = None,
) -> Geno:
    """Sample uniform ``[0.0, 1.0)`` `float64` genomes, shape `(*batch_shape, size)`."""
    rng = as_rng(rng)
    return rng.random((*as_int_tuple(batch_shape), size))
