from abc import ABC, abstractmethod
from bisect import bisect_right
from dataclasses import dataclass, KW_ONLY
from functools import cached_property
from itertools import accumulate
from typing import Any, Final

from ._types import OmittedT, OMITTED


class Domain(ABC):
    @abstractmethod
    def get_value(self, gene: float) -> Any: ...


@dataclass(frozen=True)
class Omit(Domain):
    def get_value(self, gene: float) -> OmittedT:
        _ = gene
        return OMITTED


OMIT: Final = Omit()


@dataclass(frozen=True)
class Const(Domain):
    value: Any
    def get_value(self, gene: float) -> Any:
        _ = gene
        return self.value


@dataclass(frozen=True)
class Real(Domain):
    lo: float
    hi: float
    _: KW_ONLY
    log: bool = False

    def __post_init__(self) -> None:
        if self.hi < self.lo:
            raise ValueError("'hi' must be greater than or equal to 'lo'")
        if self.log and self.lo <= 0.0:
            raise ValueError("If 'log == True', 'lo' must be greater than 0.0")

    def get_value(self, gene: float) -> float:
        if self.log:
            return _log_scale(self.lo, self.hi, gene)
        return (self.hi - self.lo) * gene + self.lo


@dataclass(frozen=True)
class Integer(Domain):
    lo: int
    hi: int
    _: KW_ONLY
    log: bool = False

    def __post_init__(self) -> None:
        if self.hi < self.lo:
            raise ValueError("'hi' must be greater than or equal to 'lo'")
        if self.log and self.lo <= 0:
            raise ValueError("If 'log == True', 'lo' must be greater than 0")

    def get_value(self, gene: float) -> int:
        if not self.log:
            return min(int((self.hi - self.lo + 1) * gene) + self.lo, self.hi)
        x = _log_scale(self.lo - 0.5, self.hi + 0.5, gene)
        return min(max(round(x), self.lo), self.hi)


@dataclass(frozen=True)
class Choice(Domain):
    choices: tuple[Any, ...]
    _: KW_ONLY
    ordinal: bool = False
    weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.weights is not None and len(self.choices) != len(self.weights):
            raise ValueError("Length of 'weights' must equal length of 'choices'")

    @cached_property
    def _cumulative_weights(self) -> tuple[float, ...]:
        if self.weights is None:
            return tuple(accumulate(
                index / len(self.choices)
                for index in range(len(self.choices))
            ))
        total_weight = sum(self.weights)
        return tuple(accumulate(
            weight / total_weight
            for weight in self.weights
        ))

    def get_value(self, gene: float) -> Any:
        if self.weights is None:
            return self.choices[int(len(self.choices) * gene)]
        index = bisect_right(self._cumulative_weights, gene)
        return self.choices[min(index, len(self.choices) - 1)]


def _log_scale(lo: float, hi: float, t: float) -> float:
    return lo * (hi / lo) ** t
