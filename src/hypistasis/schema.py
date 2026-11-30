from collections.abc import Mapping
from .domains import Domain
from .frozen_schema import FrozenSchema
from .rules import Rule, Always


class Schema:
    def __init__(
        self,
        rules: Mapping[str, Domain | Rule] = {},
        hidden: set[str] = set(),
    ) -> None:
        self._rules: dict[str, Rule] = {
            name: rule if isinstance(rule, Rule) else Always(rule)
            for name, rule in rules.items()
        }
        self._hidden: set[str] = hidden

    def __getitem__(self, name: str) -> Rule:
        return self._rules[name]

    def __setitem__(self, name: str, rule: Rule) -> None:
        self._rules[name] = rule

    def set(
        self,
        name: str,
        rule: Domain | Rule,
        *,
        hidden: bool = False,
    ) -> None:
        if hidden:
            self._hidden.add(name)
        else:
            self._hidden.discard(name)
        if isinstance(rule, Domain):
            self._rules[name] = Always(rule)
            return
        self._rules[name] = rule

    def pop(self, name: str) -> Rule | None:
        if name not in self._rules:
            return None
        return self._rules.pop(name)

    @property
    def size(self) -> int:
        return len(self._rules)

    def freeze(self) -> FrozenSchema:
        return FrozenSchema(frozendict(**self._rules), frozenset(self._hidden))
