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


"""Sentinel enum values representing omitted genes and unset arguments."""


from enum import StrEnum
from typing import Final


class OmittedT(StrEnum):
    """Sentinel type indicating an inactive or omitted gene value.

    Use `OMITTED` instead of instantiating this class.
    """

    OMITTED = "OMITTED"
    def __str__(self) -> str:
        """Return `OMITTED` as a string."""
        return self.OMITTED.name

    def __repr__(self) -> str:
        """Return `repr` of `OMITTED`."""
        return repr(str(self))


OMITTED: Final = OmittedT.OMITTED
"""Sentinel value representing an omitted gene or missing parent."""


class UnsetT(StrEnum):
    """Sentinel type indicating an unspecified optional argument.

    Use `UNSET` instead of instantiating this class.
    """

    UNSET = "UNSET"
    def __str__(self) -> str:
        """Return `UNSET` as a string."""
        return self.UNSET.name

    def __repr__(self) -> str:
        """Return `repr` of `UNSET`."""
        return repr(str(self))


UNSET: Final = UnsetT.UNSET
"""Sentinel value indicating no replacement was provided."""
