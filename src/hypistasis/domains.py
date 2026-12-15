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


"""Parameter search domains mapping gene values to and from phenotype values."""


from abc import ABC, abstractmethod
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field
from functools import cached_property
from itertools import accumulate
import math
from typing import Any, ClassVar, Final, Literal, Self

from ._sentinels import OMITTED, UNSET
from ._typing import Distribution, ToRng, as_rng, validate_not_str
from .distributions import Uniform, LogUniform, Normal


BELOW_1 = math.nextafter(1.0, 0.0)


class Domain(ABC):
    """Abstract base class for gene domains supporting decoding and encoding."""

    @abstractmethod
    def decode(self, gene: float) -> Any:
        """Decode a normalized `gene` value in ``[0.0, 1.0)`` into a domain value."""

    @abstractmethod
    def encode(self, value: Any, rng: ToRng | Literal[UNSET] = UNSET) -> float:
        """Encode a domain `value` into a normalized gene value."""


@dataclass(frozen=True)
class Omit(Domain):
    """Domain that always produces `OMITTED`.

    Use `OMIT` singleton instead of instantiating this class directly.
    """

    def decode(self, gene: float) -> Literal[OMITTED]:
        """Return `OMITTED`."""
        _ = gene
        return OMITTED

    def encode(self, value: Any = None, rng: ToRng | Literal[UNSET] = UNSET) -> float:
        """Validate that `value` is `OMITTED` and return ``0.5``."""
        if value is not OMITTED:
            raise ValueError(f"{value} must be {OMITTED!r}")
        if rng is UNSET:
            return 0.5
        return as_rng(rng).random()


OMIT: Final = Omit()
"""Shared singleton `Omit` domain instance."""


@dataclass(frozen=True)
class Const(Domain):
    """Domain that always resolves to a constant `value`."""

    value: Any

    def decode(self, gene: float) -> Any:
        """Return `value`."""
        _ = gene
        return self.value

    def encode(self, value: Any, rng: ToRng | Literal[UNSET] = UNSET) -> float:
        """Validate that `value` equals `value` and return ``0.5``."""
        if value != self.value:
            raise ValueError(f"{value} must match {self.value}")
        if rng is UNSET:
            return 0.5
        return as_rng(rng).random()


@dataclass(frozen=True)
class Real(Domain):
    """Continuous domain bounded by `lo` and `hi` under a `dist` distribution."""

    lo: float
    hi: float
    _: KW_ONLY
    dist: Distribution = Uniform()
    _u_lo: float = field(init=False, repr=False, compare=False)
    _u_hi: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate `lo` and `hi` bounds and cache CDF endpoints."""
        if self.hi < self.lo:
            raise ValueError("'hi' must be greater than or equal to 'lo'")
        u_lo, u_hi = self.dist.cdf(self.lo), self.dist.cdf(self.hi)
        if self.lo < self.hi and not u_lo < u_hi:
            raise ValueError("No probability mass between 'lo' and 'hi'")
        object.__setattr__(self, "_u_lo", u_lo)
        object.__setattr__(self, "_u_hi", u_hi)

    @classmethod
    def log_uniform(cls, lo: float, hi: float) -> Self:
        """Construct a `Real` domain using a `LogUniform` distribution."""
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
        """Construct a `Real` domain using a `Normal` distribution."""
        return cls(lo, hi, dist=Normal(mu, sigma))

    def decode(self, gene: float) -> float:
        """Decode a `gene` in ```[0.0, 1.0)``` to a float in ``[lo, hi]``."""
        t = gene / BELOW_1
        if t >= 1.0 or self.lo==self.hi:
            return self.hi
        if t <= 0.0:
            return self.lo
        u = self._u_lo + (self._u_hi - self._u_lo) * t
        return min(max(self.dist.inv_cdf(u), self.lo), self.hi)

    def encode(self, value: float, rng: ToRng | Literal[UNSET] = UNSET) -> float:
        """Encode a float `value` in ``[lo, hi]`` to a normalized gene."""
        if not self.lo <= value <= self.hi:
            raise ValueError(f"{value} not in range ({self.lo}, {self.hi})")
        if self.lo == self.hi:
            return 0.5 if rng is UNSET else as_rng(rng).random()
        t = (self.dist.cdf(value) - self._u_lo) / (self._u_hi - self._u_lo)
        return min(max(t, 0.0), 1.0) * BELOW_1


@dataclass(frozen=True)
class Integer(Domain):
    """Discrete integer domain bounded by `lo` and `hi` under a `dist` distribution."""

    lo: int
    hi: int
    _: KW_ONLY
    dist: Distribution = Uniform()
    _real: Real = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate `lo` and `hi` bounds and build the backing `Real` domain."""
        if self.hi < self.lo:
            raise ValueError("'hi' must be greater than or equal to 'lo'")
        object.__setattr__(self, "_real", Real(
            self.lo - 0.5,
            self.hi + 0.5,
            dist=self.dist,
        ))

    @classmethod
    def log_uniform(cls, lo: int, hi: int) -> Self:
        """Construct an `Integer` domain using a `LogUniform` distribution."""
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
        """Construct an `Integer` domain using a `Normal` distribution."""
        return cls(lo, hi, dist=Normal(mu, sigma))

    def decode(self, gene: float) -> int:
        """Decode a `gene` in ```[0.0, 1.0)``` to an integer in ``[lo, hi]``."""
        value = self._real.decode(gene)
        return min(max(math.floor(value + 0.5), self.lo), self.hi)

    def encode(self, value: int, rng: ToRng | Literal[UNSET] = UNSET) -> float:
        """Encode an integer `value` in ``[lo, hi]`` to a normalized gene."""
        if not self.lo <= value <= self.hi:
            raise ValueError(f"{value} not in range ({self.lo}, {self.hi})")
        alpha = 0.5 if rng is UNSET else as_rng(rng).random()
        t_lo = self._real.encode(value - 0.5)
        return t_lo + alpha * (self._real.encode(value + 0.5) - t_lo)


@dataclass(frozen=True)
class Choice(Domain):
    """Categorical or ordinal domain over `choices` with optional weights."""

    k: ClassVar[int] = 2 ** 20
    choices: Sequence[Any]
    _: KW_ONLY
    ordinal: bool = False
    weights: Sequence[float] | None = None

    def __post_init__(self) -> None:
        """Normalize `choices` and validate optional `weights`."""
        validate_not_str(self.choices, "choices")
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

    def decode(self, gene: float) -> Any:
        """Decode a `gene` value in ``[0.0, 1.0)`` into one of `choices`."""
        choices = tuple(self.choices)
        if self.ordinal:
            t = gene
        else:
            t = (self.k * gene) % 1.0
        if self.weights is None:
            return choices[int(len(choices) * t)]
        index = bisect_right(self._cumulative_weights, t)
        return choices[min(index, len(choices) - 1)]

    def encode(self, value: Any, rng: ToRng | Literal[UNSET] = UNSET) -> float:
        """Encode a `value` from `choices` into a normalized gene."""
        index = next((
            index
            for index, choice in enumerate(self.choices)
            if choice == value
        ), None)
        if index is None:
            raise ValueError(f"{value} not in choices {self.choices}")
        alpha = 0.5 if rng is UNSET else as_rng(rng).random()
        if self.weights is None:
            t = (index + alpha) / len(tuple(self.choices))
        else:
            t_lo = 0.0 if index == 0 else self._cumulative_weights[index - 1]
            t = t_lo + alpha * (self._cumulative_weights[index] - t_lo)
        if self.ordinal:
            return t
        return (t + self.k // 2) / self.k
