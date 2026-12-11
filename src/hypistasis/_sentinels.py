from enum import StrEnum
from typing import Final


class OmittedT(StrEnum):
    OMITTED = "OMITTED"
    def __str__(self) -> str: return self.OMITTED.name
    def __repr__(self) -> str: return repr(str(self))


OMITTED: Final = OmittedT.OMITTED


class UnsetT(StrEnum):
    UNSET = "UNSET"
    def __str__(self) -> str: return self.UNSET.name
    def __repr__(self) -> str: return repr(str(self))


UNSET: Final = UnsetT.UNSET
