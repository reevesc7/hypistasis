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


"""Composable variation pipelines for batched mutation and crossover."""


from enum import StrEnum
from typing import Callable

from hypistasis._typing import Geno, GenoLike, ToRng, as_rng
from hypistasis.geno import as_valid_genos
from .crossover import crossover
from .mutation import gaussian_mut
from .normalization import flatten_groups, reflect_normalize
from .selection import select_min_k_genes, p_select_genes


class FlattenOp(StrEnum):
    """Strategies for flattening symmetric crossover offspring groups."""

    NONE = "none"
    GROUP = "group"
    INTERLEAVE = "interleave"


def gaussian_mut_pipeline(
    geno: GenoLike,
    p: float,
    sigma: float,
    *,
    min_k: int = 0,
    normalizer: Callable[[GenoLike], Geno] = reflect_normalize,
    rng: ToRng = None,
) -> Geno:
    """Select genes, apply Gaussian mutation, and normalize resulting genomes."""
    rng = as_rng(rng)
    geno = as_valid_genos(geno)
    mask = p_select_genes(p, geno.shape, rng)
    if min_k > 0:
        mask = select_min_k_genes(mask, min_k, rng)
    return normalizer(gaussian_mut(geno, mask, sigma, rng))


def crossover_pipeline(
    parent_1: GenoLike,
    parent_2: GenoLike,
    *,
    p: float = 0.5,
    min_k: int = 0,
    symmetric: bool = False,
    flatten: FlattenOp | str = FlattenOp.NONE,
    rng: ToRng = None,
) -> Geno:
    """Select crossover loci, recombine parents, and optionally flatten offspring."""
    rng = as_rng(rng)
    parent_1 = as_valid_genos(parent_1)
    parent_2 = as_valid_genos(parent_2)
    mask = p_select_genes(p, parent_1.shape, rng)
    if min_k > 0:
        mask = select_min_k_genes(mask, min_k, rng)
    offspring = crossover(parent_1, parent_2, mask, symmetric=symmetric)
    if flatten != FlattenOp.NONE:
        offspring = flatten_groups(
            offspring,
            interleave=flatten is FlattenOp.INTERLEAVE,
        )
    return offspring
