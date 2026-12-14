from dataclasses import dataclass
import math
import statistics

from ._typing import Distribution


@dataclass(frozen=True)
class Uniform(Distribution):
    def cdf(self, x: float) -> float:
        return x

    def inv_cdf(self, u: float) -> float:
        return u


@dataclass(frozen=True)
class LogUniform(Distribution):
    def cdf(self, x: float) -> float:
        return math.log(x)

    def inv_cdf(self, u: float) -> float:
        return math.exp(u)


@dataclass(frozen=True)
class Normal(Distribution):
    mu: float = 0.0
    sigma: float = 1.0

    def _ndist(self) -> statistics.NormalDist:
        return statistics.NormalDist(self.mu, self.sigma)

    def cdf(self, x: float) -> float:
        return self._ndist().cdf(x)

    def inv_cdf(self, u: float) -> float:
        return self._ndist().inv_cdf(u)
