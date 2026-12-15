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


"""Mutation operators for perturbing genome arrays."""


from hypistasis._typing import Geno, GenoLike, Mask, ToRng, as_rng
from hypistasis.geno import as_valid_genos


def gaussian_mut(
    geno: GenoLike,
    mask: Mask,
    sigma: float,
    rng: ToRng = None,
) -> Geno:
    """Add zero-mean Gaussian noise of scale `sigma` to masked positions of `geno`."""
    geno = as_valid_genos(geno)
    rng = as_rng(rng)
    step = rng.normal(0.0, sigma, geno.shape)
    return geno + mask * step
