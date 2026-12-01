from dataclasses import dataclass, field, KW_ONLY
from typing import Any, Literal, TypedDict, get_args
from .rules import Rule


GeneMetaKey = Literal["rate", "sigma"]
GENE_META_KEYS: tuple[str, ...] = get_args(GeneMetaKey)


class GeneMeta(TypedDict, total=False):
    rate: float
    sigma: float


assert set(GENE_META_KEYS) == set(GeneMeta.__annotations__), ("Keys "
    f"{GeneMetaKey} must match {GeneMeta.__name__!r} fields"
)


@dataclass(frozen=True)
class Gene:
    rule: Rule
    _: KW_ONLY
    hidden: bool = False
    meta: frozendict[str, Any] = field(default_factory=frozendict)
