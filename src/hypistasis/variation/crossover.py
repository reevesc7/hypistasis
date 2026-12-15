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


"""Crossover operators for combining parent genome arrays."""


import numpy as np

from hypistasis._typing import Geno, GenoLike, Mask
from hypistasis.geno import as_valid_genos


def crossover(
    parent_1: GenoLike,
    parent_2: GenoLike,
    mask: Mask,
    symmetric: bool = False,
) -> Geno:
    """Combine `parent_1` and `parent_2` using boolean `mask`.

    Setting `symmetric` to ``True`` optionally returns both children,
    i.e., both results of the cross.
    """
    parent_1 = as_valid_genos(parent_1)
    parent_2 = as_valid_genos(parent_2)
    child_1 = np.where(mask, parent_2, parent_1)
    if not symmetric:
        return child_1
    child_2 = np.where(mask, parent_1, parent_2)
    return np.stack([child_1, child_2], axis=-2)


