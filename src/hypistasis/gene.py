from dataclasses import dataclass, replace
from typing import Any, Self

from .rules import Rule


@dataclass(frozen=True, slots=True)
class Gene:
    rule: Rule
    hidden: bool = False

    def replace(self, **changes: Any) -> Self:
        return replace(self, **changes)
