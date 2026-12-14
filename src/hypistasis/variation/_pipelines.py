"""Composable variation pipelines for batched mutation and crossover."""


from enum import StrEnum
from typing import Callable

import numpy as np

from hypistasis._typing import Geno, GenoLike, ToRng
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
    rng = np.random.default_rng(rng)
    geno = np.asarray(geno)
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
    rng = np.random.default_rng(rng)
    parent_1 = np.asarray(parent_1)
    parent_2 = np.asarray(parent_2)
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
