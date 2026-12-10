from collections.abc import Mapping
from typing import Any, Literal, overload

from ._types import UNSET
from .domains import Const, Domain
from .frozen_schema import FrozenSchema
from .gene import Gene
from .rules import Rule, Always


class Schema:
    def __init__(
        self,
        genes: Mapping[str, Gene] = {},
        rules: Mapping[str, Rule | Domain | Any] = {},
        hidden: set[str] = set(),
    ) -> None:
        self._genes: dict[str, Gene] = dict(genes)
        for name, rule in rules.items():
            self.set_gene(name, rule, hidden=name in hidden)

    def __getitem__(self, name: str) -> Gene:
        return self._genes[name]

    def __setitem__(
        self,
        name: str,
        gene: Gene | tuple[Rule | Domain | Any, bool] | Rule | Domain | Any,
    ) -> None:
        self._genes[name] = _as_gene(gene)

    def __delitem__(self, name: str) -> None:
        del self._genes[name]

    @overload
    def get(self, name: str, default: None) -> Gene | None: ...

    @overload
    def get[_T](self, name: str, default: _T) -> Gene | _T: ...

    def get[_T](self, name: str, default: _T | None = None) -> Gene | _T | None:
        return self._genes.get(name, default)

    def pop(self, name: str) -> Gene:
        return self._genes.pop(name)

    def set_gene(
        self,
        name: str,
        rule: Rule | Domain | Any,
        hidden: bool = False,
    ) -> None:
        self._genes[name] = Gene(rule=_as_rule(rule), hidden=hidden)

    def mod_gene(
        self,
        name: str,
        rule: Rule | Domain | Any | Literal[UNSET] = UNSET,
        hidden: bool | None = None,
    ) -> None:
        gene = self._genes[name]
        if rule is UNSET:
            rule = gene.rule
        if hidden is None:
            hidden = gene.hidden
        self._genes[name] = Gene(rule=_as_rule(rule), hidden=hidden)

    def mod_rule(self, name: str, /, **rule_changes: Any) -> None:
        self._genes[name] = self._genes[name].replace(
            rule=self._genes[name].rule.replace(**rule_changes),
        )

    @property
    def size(self) -> int:
        return len(self._genes)

    def freeze(self, strict: bool = False) -> FrozenSchema:
        return FrozenSchema(frozendict(self._genes), strict)


def _as_rule(value: Any) -> Rule:
    if not isinstance(value, (Rule, Domain)):
        return Always(Const(value))
    if isinstance(value, Domain):
        return Always(value)
    return value


def _as_gene(value: Any) -> Gene:
    if isinstance(value, Gene):
        return value
    if isinstance(value, tuple) and isinstance(value[1], bool):
        return Gene(_as_rule(value[0]), value[1])
    return Gene(_as_rule(value))
