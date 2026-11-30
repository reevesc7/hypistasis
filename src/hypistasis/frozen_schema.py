from dataclasses import dataclass
from functools import cached_property
from graphlib import TopologicalSorter
import warnings
import numpy as np
from .geno import random_geno, validate_geno
from .rules import Rule
from .types import Geno, GenoLike, Pheno, PhenoProxy, FrozenPheno, ToRng, OMITTED


@dataclass(frozen=True)
class FrozenSchema:
    _rules: frozendict[str, Rule]
    _hidden: frozenset[str]

    def __post_init__(self) -> None:
        parents: set[str] = set()
        for rule in self._rules.values():
            parents.update(rule.get_parents())
        dead = self._hidden - parents
        if len(dead) != 0:
            warnings.warn(f"Dead genes in {type(self).__name__!r}: {dead}")

    def __getitem__(self, name: str) -> Rule:
        return self._rules[name]

    @cached_property
    def topo_order(self) -> tuple[str, ...]:
        graph = {
            name: rule.get_parents()
            for name, rule in self._rules.items()
        }
        return tuple(TopologicalSorter(graph).static_order())

    @cached_property
    def size(self) -> int:
        return len(self._rules)

    @cached_property
    def gene_indices(self) -> dict[str, int]:
        return {name: index for index, name in enumerate(self._rules)}

    def pheno(self, geno: GenoLike) -> FrozenPheno:
        geno = np.asarray(geno)
        validate_geno(geno)
        if geno.size != self.size:
            raise ValueError(f"Genome size  must match Schema size, {self.size}; "
                f"received size {geno.size} genome")
        pheno: Pheno = {}
        for name in self.topo_order:
            domain = self._rules[name](PhenoProxy(pheno))
            pheno[name] = domain.get_value(geno[self.gene_indices[name]])
        return FrozenPheno(**{
            name: pheno[name]
            for name in self._rules
            if pheno[name] is not OMITTED and name not in self._hidden
        })

    def random(self, rng: ToRng = None) -> tuple[Geno, FrozenPheno]:
        rng = np.random.default_rng(rng)
        geno = random_geno(self.size, rng=rng)
        return geno, self.pheno(geno)
