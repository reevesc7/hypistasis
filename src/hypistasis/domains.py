from abc import ABC, abstractmethod
from bisect import bisect_right
from dataclasses import dataclass, KW_ONLY
from functools import cached_property
from itertools import accumulate
import math
from typing import Any, ClassVar, Final

from ._sentinels import OMITTED, OmittedT
from ._typing import OrderedNotStr


BELOW_1 = math.nextafter(1.0, 0.0)


class Domain(ABC):
    @abstractmethod
    def get_value(self, gene: float) -> Any: ...

    @abstractmethod
    def encode(self, value: Any) -> float: ...


@dataclass(frozen=True)
class Omit(Domain):
    def get_value(self, gene: float) -> OmittedT:
        _ = gene
        return OMITTED

    def encode(self, value: Any = None) -> float:
        if value is not OMITTED:
            raise ValueError(f"{value} must be {OMITTED!r}")
        return 0.5


OMIT: Final = Omit()


@dataclass(frozen=True)
class Const(Domain):
    value: Any
    def get_value(self, gene: float) -> Any:
        _ = gene
        return self.value

    def encode(self, value: Any) -> float:
        if value != self.value:
            raise ValueError(f"{value} must match {self.value}")
        return 0.5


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
        t = gene / BELOW_1
        if t >= 1.0:
            return self.hi
        if not self.log:
            return self.lo + (self.hi - self.lo) * t
        return _log_scale(self.lo, self.hi, t)

    def encode(self, value: float) -> float:
        if not self.lo <= value <= self.hi:
            raise ValueError(f"{value} not in range ({self.lo}, {self.hi})")
        if self.lo == self.hi:
            return 0.5
        if self.log:
            t = _inv_log_scale(self.lo, self.hi, value)
        else:
            t = (value - self.lo) / (self.hi - self.lo)
        return min(t, 1.0) * BELOW_1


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

    def encode(self, value: int) -> float:
        if not self.lo <= value <= self.hi:
            raise ValueError(f"{value} not in range ({self.lo}, {self.hi})")
        if self.log:
            t = _inv_log_scale(self.lo - 0.5, self.hi + 0.5, value)
        else:
            t = (value - self.lo + 0.5) / (self.hi - self.lo + 1)
        return min(t, 1.0) * BELOW_1


@dataclass(frozen=True)
class Choice(Domain):
    k: ClassVar[int] = 2 ** 20
    choices: OrderedNotStr[Any]
    _: KW_ONLY
    ordinal: bool = False
    weights: OrderedNotStr[float] | None = None

    def __post_init__(self) -> None:
        choices = tuple(choice for choice in self.choices)
        if len(choices) == 0:
            raise ValueError("Must provide at least 1 choice")
        object.__setattr__(self, "choices", choices)
        if self.weights is None:
            return
        weights = tuple(weight for weight in self.weights or ())
        if not all(weight > 0.0 for weight in weights):
            raise ValueError("All weights must be >0.0")
        if len(choices) != len(weights):
            raise ValueError("Length of `weights` must equal length of `choices`")
        object.__setattr__(self, "weights", weights)

    @cached_property
    def _cumulative_weights(self) -> tuple[float, ...]:
        assert self.weights is not None
        total_weight = sum(self.weights)
        return tuple(accumulate(
            weight / total_weight
            for weight in self.weights
        ))

    def get_value(self, gene: float) -> Any:
        choices = tuple(self.choices)
        if self.ordinal:
            t = gene
        else:
            t = (self.k * gene) % 1.0
        if self.weights is None:
            return choices[int(len(choices) * t)]
        index = bisect_right(self._cumulative_weights, t)
        return choices[min(index, len(choices) - 1)]

    def encode(self, value: Any) -> float:
        index = next((
            index
            for index, choice in enumerate(self.choices)
            if choice == value
        ), None)
        if index is None:
            raise ValueError(f"{value} not in choices {self.choices}")
        if self.weights is None:
            return (index + 0.5) / len(tuple(self.choices))
        lo = 0.0 if index == 0 else self._cumulative_weights[index - 1]
        return (lo + self._cumulative_weights[index]) / 2.0


def _log_scale(lo: float, hi: float, t: float) -> float:
    return lo * (hi / lo) ** t

def _inv_log_scale(lo: float, hi: float, value: float) -> float:
    return math.log(value / lo) / math.log(hi / lo)
