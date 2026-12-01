from collections.abc import Sequence
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final, Protocol
import numpy as np
from numpy.typing import ArrayLike, NDArray


Geno = NDArray[np.float64]
GenoLike = ArrayLike
Mask = NDArray[np.bool_]


Pheno = dict[str, Any]
PhenoProxy = MappingProxyType[str, Any]
FrozenPheno = frozendict[str, Any]


ToRng = (int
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
    def __repr__(self) -> str: return self.OMITTED.name


OMITTED: Final = OmittedT.OMITTED
