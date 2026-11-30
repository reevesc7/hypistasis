from abc import ABC, abstractmethod
from collections.abc import Hashable
from dataclasses import dataclass, KW_ONLY
from typing import Callable, Protocol, runtime_checkable
from .domains import Const, Domain, OMIT
from .types import PhenoProxy, SupportsEqNe, SupportsRichComparison, OMITTED


@runtime_checkable
class Rule(Protocol):
    def get_parents(self) -> tuple[str, ...]: ...
    def __call__(self, pheno: PhenoProxy) -> Domain: ...


@dataclass(frozen=True)
class Always(Rule):
    domain: Domain

    def get_parents(self) -> tuple[str, ...]: return ()
    def __call__(self, pheno: PhenoProxy) -> Domain: return self.domain


# TODO: Maybe add opt-out func signature scraping
@dataclass(frozen=True)
class Func(Rule):
    parents: tuple[str, ...]
    func: Callable[..., Domain]

    def get_parents(self) -> tuple[str, ...]: return self.parents

    def __call__(self, pheno: PhenoProxy) -> Domain:
        return self.func(*(pheno[parent] for parent in self.parents))


@dataclass(frozen=True)
class FirstOr(Rule):
    parents: tuple[str, ...]
    domain: Domain

    def get_parents(self) -> tuple[str, ...]: return self.parents

    def __call__(self, pheno: PhenoProxy) -> Domain:
        for parent in self.parents:
            if pheno[parent] is not OMITTED:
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
    values: frozenset[Hashable]

    def get_parents(self) -> tuple[str, ...]: return self.parent,

    def passing(self, pheno: PhenoProxy) -> bool:
        return pheno[self.parent] in self.values


@dataclass(frozen=True)
class InRange(PassFail):
    parent: str
    lo: SupportsRichComparison
    hi: SupportsRichComparison

    def get_parents(self) -> tuple[str, ...]: return self.parent,

    def passing(self, pheno: PhenoProxy) -> bool:
        return self.lo <= pheno[self.parent] <= self.hi


@dataclass(frozen=True)
class Equals(PassFail):
    parent: str
    value: SupportsEqNe

    def get_parents(self) -> tuple[str, ...]: return self.parent,

    def passing(self, pheno: PhenoProxy) -> bool:
        return self.value == pheno[self.parent]


@dataclass(frozen=True)
class AllActive(PassFail):
    parents: tuple[str, ...]

    def get_parents(self) -> tuple[str, ...]: return self.parents

    def passing(self, pheno: PhenoProxy) -> bool:
        return not any(pheno[parent] is OMITTED for parent in self.parents)


@dataclass(frozen=True)
class AnyActive(PassFail):
    parents: tuple[str, ...]

    def get_parents(self) -> tuple[str, ...]: return self.parents

    def passing(self, pheno: PhenoProxy) -> bool:
        return any(pheno[parent] is not OMITTED for parent in self.parents)
