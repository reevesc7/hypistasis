"""Internal type aliases and protocols for genomes, phenotypes, and distributions."""


from collections.abc import Iterable, Iterator, Mapping, Reversible, Sequence
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray


type IterableNotStr[_T] = Iterable[_T] & ~(str | bytes)
type OrderedNotStr[_T] = (Iterator[_T] | Reversible[_T]) & ~(str | bytes)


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
