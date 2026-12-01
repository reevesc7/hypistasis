from collections.abc import Mapping
from typing import Unpack
from .domains import Domain
from .frozen_schema import FrozenSchema
from .gene import Gene, GeneMeta
from .rules import Rule, Always


class Schema:
    def __init__(
        self,
        genes: Mapping[str, Gene] = {},
        rules: Mapping[str, Domain | Rule] = {},
        hidden: set[str] = set(),
    ) -> None:
        self._genes: dict[str, Gene] = dict(genes)

    def __getitem__(self, name: str) -> Gene: return self._genes[name]
    def __setitem__(self, name: str, gene: Gene) -> None: self._genes[name] = gene
    def __delitem__(self, name: str) -> None: del self._genes[name]
    def get(self, name: str) -> Gene | None: return self._genes.get(name)
    def pop(self, name: str) -> Gene: return self._genes.pop(name)

    def set(
        self,
        name: str,
        *,
        rule: Domain | Rule,
        hidden: bool = False,
        **meta: Unpack[GeneMeta],
    ) -> None:
        if isinstance(rule, Domain):
            rule = Always(rule)
        self._genes[name] = Gene(rule, hidden=hidden, meta=frozendict(**dict(meta)))

    def mod(
        self,
        name: str,
        *,
        rule: Domain | Rule | None = None,
        hidden: bool | None = None,
        **meta: Unpack[GeneMeta],
    ) -> None:
        gene = self._genes[name]
        if isinstance(rule, Domain):
            rule = Always(rule)
        if rule is None:
            rule = gene.rule
        if hidden is None:
            hidden = gene.hidden
        self._genes[name] = Gene(rule, hidden=hidden, meta=gene.meta | dict(meta))

    @property
    def size(self) -> int:
        return len(self._genes)

    def freeze(self) -> FrozenSchema:
        return FrozenSchema(frozendict(**self._genes))
