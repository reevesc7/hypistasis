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


"""Conditional rules that select a gene `Domain` from resolved parent phenotypes."""


from abc import ABC, abstractmethod
from collections.abc import Iterable, Hashable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, replace
from typing import Any, Callable, Self
import warnings

from ._sentinels import OMITTED
from ._typing import PhenoProxy, SupportsRichComparison, validate_not_str
from .domains import Const, Domain, OMIT


@dataclass(frozen=True)
class Rule(ABC):
    """Abstract base class for rules that map a phenotype view to a `Domain`."""

    @abstractmethod
    def get_parents(self) -> tuple[str, ...]:
        """Return parent gene names referenced by this rule."""

    @abstractmethod
    def __call__(self, pheno: PhenoProxy) -> Domain:
        """Evaluate the active `Domain`, given `pheno`."""

    def replace(self, **changes: Any) -> Self:
        """Return a copy of this rule with updated fields."""
        return replace(self, **changes)


@dataclass(frozen=True)
class Always(Rule):
    """Rule that unconditionally returns `domain`."""

    domain: Domain

    def get_parents(self) -> tuple[str, ...]:
        """Return an empty tuple; `Always` has no conditions on parents."""
        return ()

    def __call__(self, pheno: PhenoProxy) -> Domain:
        """Return `domain` withoun inspecting `pheno`."""
        _ = pheno
        return self.domain


@dataclass(frozen=True)
class Func(Rule):
    """Rule delegating domain selection to `func`, with positional and keyword parents.

    `func` must accept a `PhenoProxy` and return a `Domain`.
    `kw_parents` keys correspond to keywords of `func`, values to `parent` gene names.
    """

    func: Callable[..., Domain]
    _: KW_ONLY
    parents: Sequence[str] = ()
    kw_parents: Iterable[str] | Mapping[str, str] = frozendict()

    def __post_init__(self) -> None:
        """Normalize `parents` to a tuple and `kw_parents` to a `frozendict`."""
        validate_not_str(self.parents, "parents")
        validate_not_str(self.kw_parents, "kw_parents")
        object.__setattr__(self, "parents", tuple(self.parents))
        if isinstance(self.kw_parents, Mapping):
            object.__setattr__(self, "kw_parents", frozendict(self.kw_parents))
        else:
            object.__setattr__(self, "kw_parents", frozendict({
                parent: parent
                for parent in self.kw_parents
            }))

    def get_parents(self) -> tuple[str, ...]:
        """Return positional and keyword parent gene names."""
        assert isinstance(self.kw_parents, frozendict)
        return (*self.parents, *self.kw_parents.values())

    def __call__(self, pheno: PhenoProxy) -> Domain:
        """Invoke `func` with resolved parent values from `pheno`."""
        assert isinstance(self.kw_parents, frozendict)
        return self.func(*(pheno.get(parent, OMITTED) for parent in self.parents), **{
            key: pheno.get(parent, OMITTED)
            for key, parent in self.kw_parents.items()
        })


@dataclass(frozen=True)
class FirstOr(Rule):
    """Rule returning a `Const` domain for the first present parent, or `domain`."""

    parents: Sequence[str]
    domain: Domain

    def __post_init__(self) -> None:
        """Normalize `parents` to a tuple."""
        validate_not_str(self.parents, "parents")
        object.__setattr__(self, "parents", tuple(self.parents))

    def get_parents(self) -> tuple[str, ...]:
        """Return candidate parent gene names in priority order."""
        return tuple(self.parents)

    def __call__(self, pheno: PhenoProxy) -> Domain:
        """Return `Const` of the first non-`OMITTED` parent or fall back to `domain`."""
        for parent in self.parents:
            if pheno.get(parent, OMITTED) is not OMITTED:
                return Const(pheno[parent])
        return self.domain


@dataclass(frozen=True)
class PassFail(Rule, ABC):
    """Abstract rule choosing between `if_pass` and `if_fail` domains."""

    _: KW_ONLY
    if_pass: Domain = OMIT
    if_fail: Domain = OMIT

    @abstractmethod
    def passing(self, pheno: PhenoProxy) -> bool:
        """Return ``True`` if the condition holds for `pheno`."""

    def __call__(self, pheno: PhenoProxy) -> Domain:
        """Return `if_pass` when `passing` is ``True``, otherwise `if_fail`."""
        return self.if_pass if self.passing(pheno) else self.if_fail


@dataclass(frozen=True)
class In(PassFail):
    """Rule passing when a parent value belongs to `values`."""

    parent: str
    values: Iterable[Hashable]

    def __post_init__(self) -> None:
        """Normalize `values` to a `frozenset`."""
        validate_not_str(self.values, "values")
        object.__setattr__(self, "values", frozenset(self.values))

    def get_parents(self) -> tuple[str, ...]:
        """Return a single-element tuple containing `parent`."""
        return self.parent,

    def passing(self, pheno: PhenoProxy) -> bool:
        """Check whether `parent` in `pheno` is in `values`."""
        return pheno.get(self.parent, OMITTED) in self.values


@dataclass(frozen=True)
class InRange(PassFail):
    """Rule passing when a present parent value satisfies ``lo <= value <= hi``."""

    parent: str
    lo: SupportsRichComparison = float("-inf")
    hi: SupportsRichComparison = float("inf")

    def get_parents(self) -> tuple[str, ...]:
        """Return a single-element tuple containing `parent`."""
        return self.parent,

    def passing(self, pheno: PhenoProxy) -> bool:
        """Check whether `parent` is present and within ``[lo, hi]``."""
        if not _name_is_set(self.parent, pheno):
            warnings.warn(
                f"Parent of {type(self).__name__!r} is {OMITTED!r}; treated as "
                    "failing, but an unknown, downstream default could pass",
                stacklevel=5,
            )
            return False
        return self.lo <= pheno[self.parent] <= self.hi


@dataclass(frozen=True)
class Equals(PassFail):
    """Rule passing when a parent value equals `value`."""

    parent: str
    value: Any

    def get_parents(self) -> tuple[str, ...]:
        """Return a single-element tuple containing `parent`."""
        return self.parent,

    def passing(self, pheno: PhenoProxy) -> bool:
        """Check whether `parent` in `pheno` equals `value`."""
        return self.value == pheno.get(self.parent, OMITTED)


@dataclass(frozen=True)
class AllSet(PassFail):
    """Rule passing when every parent in `parents` is present and not `OMITTED`."""

    parents: Iterable[str]

    def __post_init__(self) -> None:
        """Normalize `parents` to a tuple."""
        validate_not_str(self.parents, "parents")
        object.__setattr__(self, "parents", tuple(self.parents))

    def get_parents(self) -> tuple[str, ...]:
        """Return all parent gene names."""
        return tuple(self.parents)

    def passing(self, pheno: PhenoProxy) -> bool:
        """Return `True` if no parent in `parents` is `OMITTED`."""
        return all(_name_is_set(parent, pheno) for parent in self.parents)


@dataclass(frozen=True)
class AnySet(PassFail):
    """Rule passing when at least one parent in `parents` is not `OMITTED`."""

    parents: Iterable[str]

    def __post_init__(self) -> None:
        """Normalize `parents` to a tuple."""
        validate_not_str(self.parents, "parents")
        object.__setattr__(self, "parents", tuple(self.parents))

    def get_parents(self) -> tuple[str, ...]:
        """Return all parent gene names."""
        return tuple(self.parents)

    def passing(self, pheno: PhenoProxy) -> bool:
        """Return `True` if any parent in `parents` is not `OMITTED`."""
        return any(_name_is_set(parent, pheno) for parent in self.parents)


def _name_is_set(name: str, pheno: PhenoProxy) -> bool:
    parent_value = pheno.get(name, OMITTED)
    return parent_value is not OMITTED
