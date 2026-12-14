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
PhenoLike = Mapping[str, Any]
PhenoProxy = MappingProxyType[str, Any]
FrozenPheno = frozendict[str, Any]


type ToRng = (int
    | Sequence[int]
    | np.random.BitGenerator
    | np.random.Generator
    | np.random.SeedSequence
    | None)


class SupportsEqNe(Protocol):
    def __eq__(self, other: Any, /) -> bool: ...
    def __ne__(self, other: Any, /) -> bool: ...


class SupportsRichComparison(Protocol):
    def __eq__(self, other: Any, /) -> bool: ...
    def __ne__(self, other: Any, /) -> bool: ...
    def __lt__(self, other: Any, /) -> bool: ...
    def __gt__(self, other: Any, /) -> bool: ...
    def __le__(self, other: Any, /) -> bool: ...
    def __ge__(self, other: Any, /) -> bool: ...
