from dataclasses import dataclass
from typing import Callable

import numpy as np
from ._types import Geno, GenoLike, Mask, ToRng


def reflect_normalize(geno: GenoLike) -> Geno:
    geno = np.asarray(geno)
    y = np.mod(geno, 2.0)
    return np.minimum(np.where(y > 1.0, 2.0 - y, y), np.nextafter(1.0, 0.0))


# TODO: Consider making selectors pure functions instead
# TODO: Allow 'PSelector' to take NDArray[np.float64]
@dataclass(frozen=True)
class PSelector:
    p: float

    def __call__(self, shape: int | tuple[int], rng: ToRng = None) -> Mask:
        rng = np.random.default_rng(rng)
        return rng.random(shape) < self.p


@dataclass(frozen=True)
class KSelector:
    k: int

    def __call__(self, shape: int | tuple[int], rng: ToRng = None) -> Mask:
        rng = np.random.default_rng(rng)
        indices = np.argpartition(-rng.random(shape), self.k - 1, axis=-1)[..., :self.k]
        mask = np.zeros(shape, dtype=bool)
        np.put_along_axis(mask, indices, True, axis=-1)
        return mask


@dataclass(frozen=True)
class GaussianMut:
    sigma: float
    normalizer: Callable[[Geno], Geno] = reflect

    def __call__(self, geno: GenoLike, mask: Mask, rng: ToRng = None) -> Geno:
        geno = np.asarray(geno)
        rng = np.random.default_rng(rng)
        step = rng.normal(0.0, self.sigma, geno.shape)
        return reflect(geno + mask * step)
