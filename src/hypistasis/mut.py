from enum import StrEnum
from typing import Callable

import numpy as np
from ._typing import Geno, GenoLike, Mask, ToRng


class FlattenOp(StrEnum):
    NONE = "none"
    GROUP = "group"
    INTERLEAVE = "interleave"


def reflect_normalize(geno: GenoLike) -> Geno:
    geno = np.asarray(geno)
    y = np.mod(geno, 2.0)
    return np.minimum(np.where(y > 1.0, 2.0 - y, y), np.nextafter(1.0, 0.0))


def p_select_genes(p: float, shape: int | tuple[int, ...], rng: ToRng = None) -> Mask:
    rng = np.random.default_rng(rng)
    return rng.random(shape) < p


def select_k_genes(k: int, shape: int | tuple[int, ...], rng: ToRng = None) -> Mask:
    rng = np.random.default_rng(rng)
    indices = np.argpartition(-rng.random(shape), k - 1, axis=-1)[..., :k]
    mask = np.zeros(shape, dtype=bool)
    np.put_along_axis(mask, indices, True, axis=-1)
    return mask


def unselected_genos(mask: Mask, min_k: int = 1) -> Mask:
    return np.sum(mask, axis=-1) < min_k


def select_min_k_genes(mask: Mask, min_k: int, rng: ToRng = None) -> Mask:
    rng = np.random.default_rng(rng)
    unselected = unselected_genos(mask, min_k)
    if unselected.any():
        mask = mask.copy()
        mask[unselected] = select_k_genes(min_k, mask.shape, rng)[unselected]
    return mask


def gaussian_mut(
    geno: GenoLike,
    mask: Mask,
    sigma: float,
    rng: ToRng = None,
) -> Geno:
    geno = np.asarray(geno)
    rng = np.random.default_rng(rng)
    step = rng.normal(0.0, sigma, geno.shape)
    return geno + mask * step


def gaussian_mut_pipeline(
    geno: GenoLike,
    p: float,
    sigma: float,
    *,
    min_k: int = 0,
    normalizer: Callable[[GenoLike], Geno] = reflect_normalize,
    rng: ToRng = None,
) -> Geno:
    rng = np.random.default_rng(rng)
    geno = np.asarray(geno)
    mask = p_select_genes(p, geno.shape, rng)
    if min_k > 0:
        mask = select_min_k_genes(mask, min_k, rng)
    return normalizer(gaussian_mut(geno, mask, sigma, rng))


def crossover(
    parent_1: GenoLike,
    parent_2: GenoLike,
    mask: Mask,
    symmetric: bool = False,
) -> Geno:
    parent_1 = np.asarray(parent_1)
    parent_2 = np.asarray(parent_2)
    child_1 = np.where(mask, parent_2, parent_1)
    if not symmetric:
        return child_1
    child_2 = np.where(mask, parent_1, parent_2)
    return np.stack([child_1, child_2], axis=-2)


def flatten_groups(groups: GenoLike, interleave: bool = False) -> Geno:
    groups = np.asarray(groups)
    if groups.ndim < 3:
        return groups
    if not interleave:
        groups = np.swapaxes(groups, -3, -2)
    return groups.reshape(*groups.shape[:-3], -1, groups.shape[-1])


def crossover_pipeline(
    parent_1: GenoLike,
    parent_2: GenoLike,
    *,
    p: float = 0.5,
    min_k: int = 0,
    symmetric: bool = False,
    flatten: FlattenOp = FlattenOp.NONE,
    rng: ToRng = None,
) -> Geno:
    rng = np.random.default_rng(rng)
    parent_1 = np.asarray(parent_1)
    parent_2 = np.asarray(parent_2)
    mask = p_select_genes(p, parent_1.shape, rng)
    if min_k > 0:
        mask = select_min_k_genes(mask, min_k, rng)
    offspring = crossover(parent_1, parent_2, mask, symmetric=symmetric)
    if flatten is not FlattenOp.NONE:
        offspring = flatten_groups(
            offspring,
            interleave=flatten is FlattenOp.INTERLEAVE,
        )
    return offspring
