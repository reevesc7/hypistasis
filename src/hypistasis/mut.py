from typing import Callable

import numpy as np
from ._types import Geno, GenoLike, Mask, ToRng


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
        print(mask)
        mask[unselected] = select_k_genes(
            min_k,
            mask.shape,
            rng,
        )[unselected]
        print(mask)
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
