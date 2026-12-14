import numpy as np

from hypistasis._typing import Geno, GenoLike, Mask, ToRng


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
