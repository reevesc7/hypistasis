from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from graphlib import TopologicalSorter
from typing import Any
import warnings
import numpy as np
from .gene import Gene, GeneMetaKey
from .geno import random_geno, validate_geno
from .rules import Rule
from ._types import Geno, GenoLike, Pheno, PhenoProxy, FrozenPheno, ToRng, OMITTED


@dataclass(frozen=True)
class FrozenSchema:
    _genes: frozendict[str, Gene]

    def __post_init__(self) -> None:
        parents = {
            parent
            for gene in self._genes.values()
            for parent in gene.rule.get_parents()
        }
        if len(missing := parents - self._genes.keys()) != 0:
            raise KeyError("Missing parents in "
                f"{type(self).__name__!r}: {sorted(missing)}")
        hidden = {name for name, gene in self._genes.items() if gene.hidden}
        if len(dead := hidden - parents) != 0:
            warnings.warn(f"Dead genes in {type(self).__name__!r}: {sorted(dead)}")

    def __getitem__(self, name: str) -> Gene: return self._genes[name]
    def get(self, name: str) -> Gene | None: return self._genes.get(name)

    @cached_property
    def size(self) -> int:
        return len(self._genes)

    @cached_property
    def topo_order(self) -> tuple[str, ...]:
        graph = {
            name: gene.rule.get_parents()
            for name, gene in self._genes.items()
        }
        return tuple(TopologicalSorter(graph).static_order())

    @cached_property
    def _resolution_data(self) -> tuple[tuple[int, str, Rule], ...]:
        indices = {name: index for index, name in enumerate(self._genes)}
        return tuple(
            (indices[name], name, self._genes[name].rule)
            for name in self.topo_order
        )

    def pheno(self, geno: GenoLike) -> FrozenPheno:
        geno = np.asarray(geno)
        validate_geno(geno)
        if geno.size != self.size:
            raise ValueError(f"Genome size  must match Schema size, {self.size}; "
                f"received size {geno.size} genome")
        pheno: Pheno = {}
        for index, name, rule in self._resolution_data:
            pheno[name] = rule(PhenoProxy(pheno)).get_value(geno[index])
        return FrozenPheno(**{
            name: pheno[name]
            for name, gene in self._genes.items()
            if not gene.hidden and pheno[name] is not OMITTED
        })

    def get_metadata(
        self,
        key: GeneMetaKey,
        default: Any,
        overrides: Mapping[str, Any] = {},
    ) -> list[Any]:
        if len(unknown_names := overrides.keys() - self._genes.keys()) != 0:
            warnings.warn(f"Unknown override gene names: {sorted(unknown_names)}")
        return [
            overrides.get(name, gene.meta.get(key, default))
            for name, gene in self._genes.items()
        ]

    def random(self, rng: ToRng = None) -> tuple[Geno, FrozenPheno]:
        rng = np.random.default_rng(rng)
        geno = random_geno(self.size, rng=rng)
        return geno, self.pheno(geno)
