from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import InitVar, dataclass, replace
from functools import cached_property
from graphlib import TopologicalSorter
from typing import Any, Literal, Self

import warnings
import numpy as np

from ._sentinels import OMITTED, UNSET
from ._typing import Geno, GenoLike, Pheno, PhenoProxy, FrozenPheno, ToRng
from .domains import Const, Domain
from .geno import random_geno, validate_geno, zero_geno
from .rules import Always, Rule


@dataclass(frozen=True, slots=True)
class Gene:
    rule: Rule
    hidden: bool = False

    def replace(self, **changes: Any) -> Self:
        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class ResolvedGeneInfo:
    name: str
    domain: Domain
    value: Any
    hidden: bool


@dataclass(frozen=True)
class FrozenSchema(Mapping[str, Gene]):
    _genes: frozendict[str, Gene]
    strict: InitVar[bool] = False

    def __post_init__(self, strict: bool) -> None:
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
        return self._genes[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._genes)

    def __len__(self) -> int:
        return len(self._genes)

    @cached_property
    def size(self) -> int:
        return len(self._genes)

    @cached_property
    def topo_order(self) -> tuple[str, ...]:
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
        indices = {name: index for index, name in enumerate(self._genes)}
        return tuple(
            (indices[name], name, self._genes[name].rule)
            for name in self.topo_order
        )

    @cached_property
    def _non_hidden_genes(self) -> tuple[str, ...]:
        return tuple(name for name, gene in self._genes.items() if not gene.hidden)

    def _geno_as_list(self, geno: GenoLike) -> list[float]:
        geno = np.asarray(geno, np.float64)
        validate_geno(geno)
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
                pheno[name] = domain.get_value(genes[index])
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
        pheno, domains = self._resolve(geno, fallbacks, overrides)
        return {name: ResolvedGeneInfo(
            name,
            domains[name],
            value,
            name not in self._non_hidden_genes,
        ) for name, value in pheno.items()}

    # TODO: Remove?
    def random(
        self,
        fallbacks: Pheno | None = None,
        overrides: Pheno | None = None,
        rng: ToRng = None,
    ) -> tuple[Geno, FrozenPheno]:
        rng = np.random.default_rng(rng)
        geno = random_geno(self.size, rng=rng)
        return geno, self.pheno(geno, fallbacks, overrides)

    def geno_from(self, pheno: Mapping[str, Any]) -> Geno:
        pheno_view = PhenoProxy(pheno)
        geno = zero_geno(self.size)
        for index, name, rule in self._resolution_data:
            try:
                geno[index] = rule(pheno_view).encode(pheno.get(name, OMITTED))
            except Exception as exc:
                exc.add_note(f"while encoding gene {name!r}")
                raise
        return geno


class Schema(MutableMapping[str, Gene]):
    def __init__(
        self,
        genes: Mapping[str, Gene] | None = None,
        rules: Mapping[str, Rule | Domain | Any] | None = None,
        hidden: set[str] = set(),
    ) -> None:
        self._genes: dict[str, Gene] = dict(genes or {})
        rules = dict(rules or {})
        for name, rule in rules.items():
            self.set_gene(name, rule, hidden=name in hidden)

    def __getitem__(self, name: str) -> Gene:
        return self._genes[name]

    def __setitem__(self, name: str, gene: Gene | Rule | Domain | Any) -> None:
        self._genes[name] = _as_gene(gene)

    def __delitem__(self, name: str) -> None:
        del self._genes[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._genes)

    def __len__(self) -> int:
        return len(self._genes)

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


def hidden(rule: Rule | Domain | Any) -> Gene:
    return Gene(_as_rule(rule), hidden=True)


def _as_gene(value: Any) -> Gene:
    if isinstance(value, Gene):
        return value
    return Gene(_as_rule(value))
