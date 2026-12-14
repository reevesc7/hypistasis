from abc import ABC, abstractmethod
from bisect import bisect_right
from dataclasses import KW_ONLY, dataclass, field
from functools import cached_property
from itertools import accumulate
import math
from typing import Any, ClassVar, Final, Self

from ._sentinels import OMITTED, OmittedT
from ._typing import Distribution, OrderedNotStr
from .distributions import Uniform, LogUniform, Normal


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
    dist: Distribution = Uniform()
    _u_lo: float = field(init=False, repr=False, compare=False)
    _u_hi: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.hi < self.lo:
            raise ValueError("'hi' must be greater than or equal to 'lo'")
        u_lo, u_hi = self.dist.cdf(self.lo), self.dist.cdf(self.hi)
        if self.lo < self.hi and not u_lo < u_hi:
            raise ValueError("No probability mass between 'lo' and 'hi'")
        object.__setattr__(self, "_u_lo", u_lo)
        object.__setattr__(self, "_u_hi", u_hi)

    @classmethod
    def log_uniform(cls, lo: float, hi: float) -> Self:
        return cls(lo, hi, dist=LogUniform())

    @classmethod
    def normal(
        cls,
        lo: float,
        hi: float,
        *,
        mu: float = 0.0,
        sigma: float = 1.0,
    ) -> Self:
        return cls(lo, hi, dist=Normal(mu, sigma))

    def get_value(self, gene: float) -> float:
        t = gene / BELOW_1
        if t >= 1.0 or self.lo==self.hi:
            return self.hi
        if t <= 0.0:
            return self.lo
        u = self._u_lo + (self._u_hi - self._u_lo) * t
        return min(max(self.dist.inv_cdf(u), self.lo), self.hi)

    def encode(self, value: float) -> float:
        if not self.lo <= value <= self.hi:
            raise ValueError(f"{value} not in range ({self.lo}, {self.hi})")
        if self.lo == self.hi:
            return 0.5
        t = (self.dist.cdf(value) - self._u_lo) / (self._u_hi - self._u_lo)
        return min(max(t, 0.0), 1.0) * BELOW_1


@dataclass(frozen=True)
class Integer(Domain):
    lo: int
    hi: int
    _: KW_ONLY
    dist: Distribution = Uniform()
    _real: Real = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.hi < self.lo:
            raise ValueError("'hi' must be greater than or equal to 'lo'")
        object.__setattr__(self, "_real", Real(
            self.lo - 0.5,
            self.hi + 0.5,
            dist=self.dist,
        ))

    @classmethod
    def log_uniform(cls, lo: int, hi: int) -> Self:
        return cls(lo, hi, dist=LogUniform())

    @classmethod
    def normal(
        cls,
        lo: int,
        hi: int,
        *,
        mu: float = 0.0,
        sigma: float = 1.0,
    ) -> Self:
        return cls(lo, hi, dist=Normal(mu, sigma))

    def get_value(self, gene: float) -> int:
        value = self._real.get_value(gene)
        return min(max(math.floor(value + 0.5), self.lo), self.hi)

    def encode(self, value: int) -> float:
        if not self.lo <= value <= self.hi:
            raise ValueError(f"{value} not in range ({self.lo}, {self.hi})")
        return (self._real.encode(value - 0.5) + self._real.encode(value + 0.5)) / 2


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
            t = (index + 0.5) / len(tuple(self.choices))
        else:
            lo = 0.0 if index == 0 else self._cumulative_weights[index - 1]
            t = (lo + self._cumulative_weights[index]) / 2.0
        if self.ordinal:
            return t
        return (t + self.k // 2) / self.k


def _log_scale(lo: float, hi: float, t: float) -> float:
    return lo * (hi / lo) ** t

def _inv_log_scale(lo: float, hi: float, value: float) -> float:
    return math.log(value / lo) / math.log(hi / lo)
