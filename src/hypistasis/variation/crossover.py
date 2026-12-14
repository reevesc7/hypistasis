"""Crossover operators for combining parent genome arrays."""


import numpy as np

from hypistasis._typing import Geno, GenoLike, Mask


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
    parent_1 = np.asarray(parent_1)
    parent_2 = np.asarray(parent_2)
    child_1 = np.where(mask, parent_2, parent_1)
    if not symmetric:
        return child_1
    child_2 = np.where(mask, parent_1, parent_2)
    return np.stack([child_1, child_2], axis=-2)


