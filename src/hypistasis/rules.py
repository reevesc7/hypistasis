from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping
from dataclasses import KW_ONLY, dataclass, replace
from typing import Any, Callable, Self
import warnings

from ._sentinels import OMITTED
from ._typing import (
    IterableNotStr,
    OrderedNotStr,
    PhenoProxy,
    SupportsRichComparison,
)
from .domains import Const, Domain, OMIT


@dataclass(frozen=True)
class Rule(ABC):
    @abstractmethod
    def get_parents(self) -> tuple[str, ...]: ...
    @abstractmethod
    def __call__(self, pheno: PhenoProxy) -> Domain: ...

    def replace(self, **changes: Any) -> Self:
        return replace(self, **changes)


@dataclass(frozen=True)
class Always(Rule):
    domain: Domain

    def get_parents(self) -> tuple[str, ...]:
        return ()

    def __call__(self, pheno: PhenoProxy) -> Domain:
        _ = pheno
        return self.domain


@dataclass(frozen=True)
class Func(Rule):
    func: Callable[..., Domain]
    _: KW_ONLY
    parents: OrderedNotStr[str] = ()
    kw_parents: IterableNotStr[str] | Mapping[str, str] = frozendict()

    def __post_init__(self) -> None:
        """Cast `parents` to `tuple` and `kw_parents` to `frozendict`."""
        object.__setattr__(self, "parents", tuple(self.parents))
        if isinstance(self.kw_parents, Mapping):
            object.__setattr__(self, "kw_parents", frozendict(self.kw_parents))
        else:
            object.__setattr__(self, "kw_parents", frozendict({
                parent: parent
                for parent in self.kw_parents
            }))

    def get_parents(self) -> tuple[str, ...]:
        assert isinstance(self.kw_parents, frozendict)
        return (*self.parents, *self.kw_parents.values())

    def __call__(self, pheno: PhenoProxy) -> Domain:
        assert isinstance(self.kw_parents, frozendict)
        return self.func(*(pheno.get(parent, OMITTED) for parent in self.parents), **{
            key: pheno.get(parent, OMITTED)
            for key, parent in self.kw_parents.items()
        })


@dataclass(frozen=True)
class FirstOr(Rule):
    parents: OrderedNotStr[str]
    domain: Domain

    def __post_init__(self) -> None:
        """Cast `parents` to `tuple`."""
        object.__setattr__(self, "parents", tuple(self.parents))

    def get_parents(self) -> tuple[str, ...]:
        return tuple(self.parents)

    def __call__(self, pheno: PhenoProxy) -> Domain:
        for parent in self.parents:
            if pheno.get(parent, OMITTED) is not OMITTED:
                return Const(pheno[parent])
        return self.domain


@dataclass(frozen=True)
class PassFail(Rule, ABC):
    _: KW_ONLY
    if_pass: Domain = OMIT
    if_fail: Domain = OMIT

    @abstractmethod
    def passing(self, pheno: PhenoProxy) -> bool: ...

    def __call__(self, pheno: PhenoProxy) -> Domain:
        return self.if_pass if self.passing(pheno) else self.if_fail


@dataclass(frozen=True)
class In(PassFail):
    parent: str
    values: IterableNotStr[Hashable]

    def __post_init__(self) -> None:
        """Cast `values` to `frozenset`."""
        object.__setattr__(self, "values", frozenset(self.values))

    def get_parents(self) -> tuple[str, ...]:
        return self.parent,

    def passing(self, pheno: PhenoProxy) -> bool:
        return pheno.get(self.parent, OMITTED) in self.values


@dataclass(frozen=True)
class InRange(PassFail):
    parent: str
    lo: SupportsRichComparison = float("-inf")
    hi: SupportsRichComparison = float("inf")

    def get_parents(self) -> tuple[str, ...]:
        return self.parent,

    def passing(self, pheno: PhenoProxy) -> bool:
        if not _name_is_present(self.parent, pheno):
            warnings.warn(
                f"Parent of {type(self).__name__!r} is {OMITTED!r}; treated as "
                    "failing, but an unknown, downstream default could pass",
                stacklevel=5,
            )
            return False
        return self.lo <= pheno[self.parent] <= self.hi


@dataclass(frozen=True)
class Equals(PassFail):
    parent: str
    value: Any

    def get_parents(self) -> tuple[str, ...]:
        return self.parent,

    def passing(self, pheno: PhenoProxy) -> bool:
        return self.value == pheno.get(self.parent, OMITTED)


@dataclass(frozen=True)
class AllSet(PassFail):
    parents: IterableNotStr[str]

    def __post_init__(self) -> None:
        """Cast `parents` to `tuple`."""
        object.__setattr__(self, "parents", tuple(self.parents))

    def get_parents(self) -> tuple[str, ...]:
        return tuple(self.parents)

    def passing(self, pheno: PhenoProxy) -> bool:
        return not any(pheno.get(parent, OMITTED) is OMITTED for parent in self.parents)


@dataclass(frozen=True)
class AnySet(PassFail):
    parents: IterableNotStr[str]

    def __post_init__(self) -> None:
        """Cast `parents` to `tuple`."""
        object.__setattr__(self, "parents", tuple(self.parents))

    def get_parents(self) -> tuple[str, ...]:
        return tuple(self.parents)

    def passing(self, pheno: PhenoProxy) -> bool:
        return any(pheno.get(parent, OMITTED) is not OMITTED for parent in self.parents)


def _name_is_present(name: str, pheno: PhenoProxy) -> bool:
    parent_value = pheno.get(name, OMITTED)
    return parent_value is not OMITTED
