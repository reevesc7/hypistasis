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


"""Normalization and reshaping helpers for genome and offspring arrays."""


import numpy as np

from hypistasis._typing import Geno, GenoLike
from hypistasis.geno import as_valid_genos


def reflect_normalize(geno: GenoLike) -> Geno:
    """Fold values into ``[0.0, 1.0)`` via periodic reflection; clamp below ``1.0``."""
    geno = np.asarray(geno)
    y = np.mod(geno, 2.0)
    return np.minimum(np.where(y > 1.0, 2.0 - y, y), np.nextafter(1.0, 0.0))


def flatten_groups(groups: GenoLike, interleave: bool = False) -> Geno:
    """Flatten trailing pair/child group axes of a 3D+ `groups` array.

    Only flattens the ``-3`` dimension of the array.
    If `interleave` is set to ``True``, group members are ordered next to one another
    in the result. Otherwise, all group members are ordered by their index within
    each group.
    """
    groups = as_valid_genos(groups)
    if groups.ndim < 3:
        return groups
    if not interleave:
        groups = np.swapaxes(groups, -3, -2)
    return groups.reshape(*groups.shape[:-3], -1, groups.shape[-1])
