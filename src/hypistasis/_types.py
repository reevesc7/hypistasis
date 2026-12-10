from collections.abc import Iterator, Reversible, Sequence
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final, Protocol, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray


T = TypeVar("T")


type Ordered[T] = Iterator[T] | Reversible[T]


type Geno = NDArray[np.float64]
type GenoLike = ArrayLike
type Mask = NDArray[np.bool_]


Pheno = dict[str, Any]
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


class OmittedT(StrEnum):
    OMITTED = "OMITTED"
    def __str__(self) -> str: return self.OMITTED.name
    def __repr__(self) -> str: return repr(str(self))


OMITTED: Final = OmittedT.OMITTED


class UnsetT(StrEnum):
    UNSET = "UNSET"
    def __str__(self) -> str: return self.UNSET.name
    def __repr__(self) -> str: return repr(str(self))


UNSET: Final = UnsetT.UNSET
