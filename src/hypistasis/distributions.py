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


"""Probability distributions providing CDF and inverse CDF mappings."""


from dataclasses import dataclass
import math
import statistics

from ._typing import Distribution


@dataclass(frozen=True)
class Uniform(Distribution):
    """Identity uniform distribution.

    Must be used with `hypistasis.domains.Real` to convert between hi and lo ranges
    and ensure `u` is in ``[0.0, 1.0)``.
    """

    def cdf(self, x: float) -> float:
        """Return `x` unchanged."""
        return x

    def inv_cdf(self, u: float) -> float:
        """Return `u` unchanged."""
        return u


@dataclass(frozen=True)
class LogUniform(Distribution):
    """Log-uniform distribution."""

    def cdf(self, x: float) -> float:
        """Return the natural log of `x`."""
        return math.log(x)

    def inv_cdf(self, u: float) -> float:
        """Return the exponential of `u`."""
        return math.exp(u)


@dataclass(frozen=True)
class Normal(Distribution):
    """Normal distribution, parameterized by `mu` and `sigma`.

    Probability densities are sampled from the normal distribution
    only in the range `[Real.lo, Real.hi]`.
    """

    mu: float = 0.0
    sigma: float = 1.0

    def _ndist(self) -> statistics.NormalDist:
        return statistics.NormalDist(self.mu, self.sigma)

    def cdf(self, x: float) -> float:
        """Evaluate the normal cumulative distribution function at `x`."""
        return self._ndist().cdf(x)

    def inv_cdf(self, u: float) -> float:
        """Evaluate the normal inverse cumulative distribution function at `u`."""
        return self._ndist().inv_cdf(u)
