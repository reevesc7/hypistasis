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


"""Internal type aliases and protocols for genomes, phenotypes, and distributions."""


from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray


type Geno = NDArray[np.float64]
type GenoLike = ArrayLike
type Mask = NDArray[np.bool_]


Pheno = dict[str, Any]
"""Mutable dictionary mapping gene names to resolved values."""
PhenoLike = Mapping[str, Any]
"""Mapping of gene names to values."""
PhenoProxy = MappingProxyType[str, Any]
"""Read-only mapping view passed to rules during evaluation."""
FrozenPheno = frozendict[str, Any]
"""Immutable mapping representing a resolved phenotype."""


type ToRng = (int
    | Sequence[int]
    | np.random.BitGenerator
    | np.random.Generator
    | np.random.SeedSequence
    | None)


def as_rng(rng: ToRng) -> np.random.Generator:
    """Normalize `rng` as a `numpy.random.Generator`, if possible."""
    return np.random.default_rng(rng)


class SupportsRichComparison(Protocol):
    """Protocol for objects supporting all six rich compariton operators."""

    def __eq__(self, other: Any, /) -> bool: ...
    def __ne__(self, other: Any, /) -> bool: ...
    def __lt__(self, other: Any, /) -> bool: ...
    def __gt__(self, other: Any, /) -> bool: ...
    def __le__(self, other: Any, /) -> bool: ...
    def __ge__(self, other: Any, /) -> bool: ...


class Distribution(Protocol):
    """Protocol for probability distributions providing `cdf` and `inv_cdf`."""

    def cdf(self, x: float) -> float: ...

    def inv_cdf(self, u: float) -> float: ...


def validate_not_str(value: Any, name: str | None = None) -> None:
    """Raise if `value` is type `str` or `bytes`."""
    if not isinstance(value, (str, bytes)):
        return
    if name is None:
        raise TypeError("Cannot accept type 'str' or 'bytes'")
    raise TypeError(f"{name!r} cannot be type 'str' or 'bytes'")
