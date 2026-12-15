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


"""Schema definitions and phenotype resolution for conditional search spaces."""


from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import InitVar, dataclass, replace
from functools import cached_property
from graphlib import TopologicalSorter
import math
from typing import Any, Literal, Self

import warnings

from ._sentinels import OMITTED, UNSET
from ._typing import (
    Geno,
    GenoLike,
    Pheno,
    PhenoLike,
    PhenoProxy,
    FrozenPheno,
    ToRng,
    as_rng,
    as_valid_geno,
)
from .domains import Const, Domain, Omit
from .geno import random_geno, zero_geno
from .rules import Always, Rule


@dataclass(frozen=True, slots=True)
class Gene:
    """Immutable gene entry pairing a `rule` with a `hidden` flag."""

    rule: Rule
    hidden: bool = False

    def replace(self, **changes: Any) -> Self:
        """Return a copy of this gene with updated fields."""
        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class ResolvedGeneInfo:
    """Resolution details for a single gene in a phenotype."""

    name: str
    domain: Domain
    value: Any
    hidden: bool


@dataclass(frozen=True)
class FrozenSchema(Mapping[str, Gene]):
    """Immutable mapping of gene names to `Gene` objects with topological resolution."""

    _genes: frozendict[str, Gene]
    strict: InitVar[bool] = False

    def __post_init__(self, strict: bool) -> None:
        """Validate parent references and hidden genes, and build `topo_order`."""
        parents = {
            parent
            for gene in self._genes.values()
            for parent in gene.rule.get_parents()
        }
        if len(missing := parents - self._genes.keys()) != 0:
            msg = (f"Missing parents in {type(self).__name__!r} will be "
                f"treated as {OMITTED!r}: {sorted(missing)}")
            if strict:
                raise KeyError(msg)
            warnings.warn(msg, stacklevel=4)
        hidden = {name for name, gene in self._genes.items() if gene.hidden}
        if len(dead := hidden - parents) != 0:
            msg = f"Dead genes in {type(self).__name__!r}: {sorted(dead)}"
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=4)
        _ = self.topo_order

    def __getitem__(self, name: str) -> Gene:
        """Return the `Gene` registered under `name`."""
        return self._genes[name]

    def __iter__(self) -> Iterator[str]:
        """Iterate over gene names in insertion order."""
        return iter(self._genes)

    def __len__(self) -> int:
        """Return the number of genes in the schema."""
        return len(self._genes)

    @cached_property
    def size(self) -> int:
        """Total number of genes in the schema."""
        return len(self._genes)

    @cached_property
    def topo_order(self) -> tuple[str, ...]:
        """Topologically sorted gene names respecting parent dependencies."""
        graph = {
            name: gene.rule.get_parents()
            for name, gene in self._genes.items()
        }
        return tuple(
            name
            for name in TopologicalSorter(graph).static_order()
            if name in self._genes
        )

    @cached_property
    def _resolution_data(self) -> tuple[tuple[int, str, Rule], ...]:
        """Sequence of ``(gene_index, name, rule) tuples in resolution order."""
        indices = {name: index for index, name in enumerate(self._genes)}
        return tuple(
            (indices[name], name, self._genes[name].rule)
            for name in self.topo_order
        )

    @cached_property
    def _non_hidden_genes(self) -> tuple[str, ...]:
        return tuple(name for name, gene in self._genes.items() if not gene.hidden)

    def _geno_as_list(self, geno: GenoLike) -> list[float]:
        geno = as_valid_geno(geno)
        if geno.size != self.size:
            raise ValueError(f"Genome size must match Schema size, {self.size}; "
                f"received size {geno.size} genome")
        return geno.tolist() # type: ignore

    def _resolve(
        self,
        geno: GenoLike,
        fallbacks: Pheno | None = None,
        overrides: Pheno | None = None,
    ) -> tuple[Pheno, dict[str, Domain]]:
        """Resolve phenotype values and active domains for `geno`."""
        genes = self._geno_as_list(geno)
        pheno: Pheno = dict(fallbacks or {})
        pheno_view = PhenoProxy(pheno)
        overrides = overrides or {}
        domains: dict[str, Domain] = {}
        for index, name, rule in self._resolution_data:
            if name in overrides:
                pheno[name] = overrides[name]
                continue
            try:
                domain = rule(pheno_view)
                domains[name] = domain
                pheno[name] = domain.decode(genes[index])
            except Exception as exc:
                exc.add_note(f"while resolving gene {name!r}")
                raise
        return pheno, domains

    def pheno(
        self,
        geno: GenoLike,
        fallbacks: Pheno | None = None,
        overrides: Pheno | None = None,
        include_hidden: bool = False,
    ) -> FrozenPheno:
        """Decode `geno` into a `FrozenPheno` mapping."""
        pheno, _ = self._resolve(geno, fallbacks, overrides)
        incl_genes = self._genes.keys() if include_hidden else self._non_hidden_genes
        return FrozenPheno(**{
            name: pheno[name]
            for name in incl_genes
            if pheno[name] is not OMITTED
        })

    def explain(
        self,
        geno: GenoLike,
        fallbacks: Pheno | None = None,
        overrides: Pheno | None = None,
    ) -> dict[str, ResolvedGeneInfo]:
        """Resolve `geno` and return `ResolvedGeneInfo` entries per gene.

        Shows what domain each value was selected from and whether each gene is hidden.
        """
        pheno, domains = self._resolve(geno, fallbacks, overrides)
        return {name: ResolvedGeneInfo(
            name,
            domains[name],
            value,
            name not in self._non_hidden_genes,
        ) for name, value in pheno.items()}

    def random(
        self,
        fallbacks: Pheno | None = None,
        overrides: Pheno | None = None,
        rng: ToRng = None,
    ) -> tuple[Geno, FrozenPheno]:
        """Sample a random genome and decode its corresponding `FrozenPheno`."""
        geno = random_geno(self.size, rng=rng)
        return geno, self.pheno(geno, fallbacks, overrides)

    def geno_from(
        self,
        pheno: PhenoLike,
        *,
        verify: bool = True,
        rng: ToRng | Literal[UNSET] = UNSET,
    ) -> Geno:
        """Encode a target phenotype mapping into a valid genome array."""
        if rng is not UNSET:
            rng = as_rng(rng)
        target = dict(pheno)
        pheno_view = PhenoProxy(target)
        geno = zero_geno(self.size)
        for index, name, rule in self._resolution_data:
            try:
                domain = rule(pheno_view)
                if (
                    self._genes[name].hidden
                    and name not in target
                    and isinstance(domain, (Const, Omit))
                ):
                    target[name] = domain.decode(0.5)
                value = target.get(name, OMITTED)
                geno[index] = domain.encode(value, rng)
            except Exception as exc:
                exc.add_note(f"while encoding gene {name!r}: "
                    f"value {value!r} into domain {domain!r}")
                raise
        if verify:
            back = self.pheno(geno, include_hidden=True)
            included = {
                name: value
                for name, value in target.items()
                if name in self._genes and value is not OMITTED
            }
            if back.keys() != included.keys() or not all(
                _is_same(back[name], included[name])
                for name in included
            ):
                raise ValueError("Phenotype is not reachable from this schema")
        return geno


class Schema(MutableMapping[str, Gene]):
    """Mutable search space builder that freezes into a `FrozenSchema."""

    def __init__(
        self,
        genes: Mapping[str, Gene] | None = None,
        rules: Mapping[str, Rule | Domain | Any] | None = None,
        hidden: set[str] = set(),
    ) -> None:
        """Initialize a `Schema` from optional `genes`, `rules`, and `hidden` names."""
        self._genes: dict[str, Gene] = dict(genes or {})
        rules = dict(rules or {})
        for name, rule in rules.items():
            self.set_gene(name, rule, hidden=name in hidden)

    def __getitem__(self, name: str) -> Gene:
        """Return the `Gene` registered under `name`."""
        return self._genes[name]

    def __setitem__(self, name: str, gene: Gene | Rule | Domain | Any) -> None:
        """Assign a `Gene`, `Rule`, `Domain`, or constant value to `name`."""
        self._genes[name] = _as_gene(gene)

    def __delitem__(self, name: str) -> None:
        """Remove the gene registered under `name`."""
        del self._genes[name]

    def __iter__(self) -> Iterator[str]:
        """Iterate over gene names in insertion order."""
        return iter(self._genes)

    def __len__(self) -> int:
        """Return the number of genes in the schema."""
        return len(self._genes)

    @cached_property
    def size(self) -> int:
        """Total number of genes in the schema."""
        return len(self._genes)

    def set_gene(
        self,
        name: str,
        rule: Rule | Domain | Any,
        hidden: bool = False,
    ) -> None:
        """Set or replace `name` with a `Gene` built from `rule` and `hidden`."""
        self._genes[name] = Gene(rule=_as_rule(rule), hidden=hidden)

    def mod_gene(
        self,
        name: str,
        rule: Rule | Domain | Any | Literal[UNSET] = UNSET,
        hidden: bool | None = None,
    ) -> None:
        """Update `rule` and/or `hidden` on an existing gene `name`."""
        gene = self._genes[name]
        if rule is UNSET:
            rule = gene.rule
        if hidden is None:
            hidden = gene.hidden
        self._genes[name] = Gene(rule=_as_rule(rule), hidden=hidden)

    def mod_rule(self, name: str, /, **rule_changes: Any) -> None:
        """Update attributes on the rule of an existing gene `name`."""
        self._genes[name] = self._genes[name].replace(
            rule=self._genes[name].rule.replace(**rule_changes),
        )

    def freeze(self, strict: bool = False) -> FrozenSchema:
        """Return an immutable `FrozenSchema` after running validation checks."""
        return FrozenSchema(frozendict(self._genes), strict)


def _as_rule(value: Any) -> Rule:
    """Coerce a `Rule`, `Domain` or constant value into a `Rule`."""
    if not isinstance(value, (Rule, Domain)):
        return Always(Const(value))
    if isinstance(value, Domain):
        return Always(value)
    return value


def hidden(rule: Rule | Domain | Any) -> Gene:
    """Wrap a `Rule`, `Domain`, or constant value in a hidden `Gene`."""
    return Gene(_as_rule(rule), hidden=True)


def _as_gene(value: Any) -> Gene:
    """Coerce a `Gene`, `Rule`, `Domain`, or constant value into a `Gene`."""
    if isinstance(value, Gene):
        return value
    return Gene(_as_rule(value))


def _is_same(a: Any, b: Any) -> bool:
    """Compare two resolved values for equality with tolerance for `float` values."""
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9)
    return type(a) is type(b) and a == b
