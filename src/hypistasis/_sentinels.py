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
