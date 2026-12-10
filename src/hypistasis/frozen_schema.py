from dataclasses import InitVar, dataclass
from functools import cached_property
from graphlib import TopologicalSorter
from typing import overload

import warnings
import numpy as np

from .gene import Gene
from .geno import random_geno, validate_geno
from .rules import Rule
from ._types import Geno, GenoLike, Pheno, PhenoProxy, FrozenPheno, ToRng, OMITTED


@dataclass(frozen=True)
class FrozenSchema:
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
            warnings.warn(msg, stacklevel=3)
        hidden = {name for name, gene in self._genes.items() if gene.hidden}
        if len(dead := hidden - parents) != 0:
            msg = f"Dead genes in {type(self).__name__!r}: {sorted(dead)}"
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=3)

    def __getitem__(self, name: str) -> Gene: return self._genes[name]

    @overload
    def get(self, name: str, default: None) -> Gene | None: ...

    @overload
    def get[_T](self, name: str, default: _T) -> Gene | _T: ...

    def get[_T](self, name: str, default: _T | None = None) -> Gene | _T | None:
        return self._genes.get(name, default)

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

    def pheno(
        self,
        geno: GenoLike,
        fallbacks: Pheno = {},
        overrides: Pheno = {},
    ) -> FrozenPheno:
        geno = np.asarray(geno)
        validate_geno(geno)
        if geno.size != self.size:
            raise ValueError(f"Genome size must match Schema size, {self.size}; "
                f"received size {geno.size} genome")
        pheno: Pheno = fallbacks
        for index, name, rule in self._resolution_data:
            if name in overrides:
                pheno[name] = overrides[name]
                continue
            pheno[name] = rule(PhenoProxy(pheno)).get_value(geno[index])
        return FrozenPheno(**{
            name: pheno[name]
            for name, gene in self._genes.items()
            if not gene.hidden and pheno[name] is not OMITTED
        })

    # TODO: Remove?
    def random(
        self,
        fallbacks: Pheno = {},
        overrides: Pheno = {},
        rng: ToRng = None,
    ) -> tuple[Geno, FrozenPheno]:
        rng = np.random.default_rng(rng)
        geno = random_geno(self.size, rng=rng)
        return geno, self.pheno(geno, fallbacks, overrides)
