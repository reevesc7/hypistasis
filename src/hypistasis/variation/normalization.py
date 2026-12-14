import numpy as np

from hypistasis._typing import Geno, GenoLike


def reflect_normalize(geno: GenoLike) -> Geno:
    geno = np.asarray(geno)
    y = np.mod(geno, 2.0)
    return np.minimum(np.where(y > 1.0, 2.0 - y, y), np.nextafter(1.0, 0.0))


def flatten_groups(groups: GenoLike, interleave: bool = False) -> Geno:
    groups = np.asarray(groups)
    if groups.ndim < 3:
        return groups
    if not interleave:
        groups = np.swapaxes(groups, -3, -2)
    return groups.reshape(*groups.shape[:-3], -1, groups.shape[-1])
