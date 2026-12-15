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


"""Boolean mask selection utilities for choosing genes to vary."""


import numpy as np

from hypistasis._typing import Mask, ToRng


def p_select_genes(p: float, shape: int | tuple[int, ...], rng: ToRng = None) -> Mask:
    """Sample a boolean mask of `shape`, with genes selected with probability `p`."""
    rng = np.random.default_rng(rng)
    return rng.random(shape) < p


def select_k_genes(k: int, shape: int | tuple[int, ...], rng: ToRng = None) -> Mask:
    """Sample a boolean mask of `shape` with exactly `k` genes selected per row."""
    if k >= (shape if isinstance(shape, int) else shape[-1]):
        return np.ones(shape, dtype=bool)
    rng = np.random.default_rng(rng)
    indices = np.argpartition(-rng.random(shape), k - 1, axis=-1)[..., :k]
    mask = np.zeros(shape, dtype=bool)
    np.put_along_axis(mask, indices, True, axis=-1)
    return mask


def unselected_genos(mask: Mask, min_k: int = 1) -> Mask:
    """Return a boolean mask of rows with fewer than `min_k` selected genes."""
    return np.sum(mask, axis=-1) < min_k


def select_min_k_genes(mask: Mask, min_k: int, rng: ToRng = None) -> Mask:
    """Ensure every row in `mask` has at least `min_k` selected genes."""
    rng = np.random.default_rng(rng)
    unselected = unselected_genos(mask, min_k)
    if unselected.any():
        mask = mask.copy()
        mask[unselected] = select_k_genes(min_k, mask.shape, rng)[unselected]
    return mask
