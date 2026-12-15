# hypistasis

Conditional search spaces for evolutionary optimization

[![CI](https://github.com/reevesc7/hypistasis/actions/workflows/ci.yml/badge.svg)](https://github.com/reevesc7/hypistasis/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/hypistasis.svg)](https://pypi.org/project/hypistasis/)
[![Python](https://img.shields.io/pypi/pyversions/hypistasis.svg)](https://pypi.org/project/hypistasis/)
[![License](https://img.shields.io/pypi/l/hypistasis.svg)](https://github.com/reevesc7/hypistasis/blob/main/COPYING.LESSER)

## Overview

hypistasis provides conditional search spaces for evolutionary optimization.
It pairs phenotype-driven rules and typed domains
with round-trip genome encoding and vectorized variation operators.
It supports
dynamic dependencies,
hidden/omitted genes,
and batched array operations
out of the box.

Define conditional search spaces with composable rules, freeze them for safe evaluation,
and evolve batch populations smoothly.

```python
import numpy as np

from hypistasis import rules, variation, Schema
from hypistasis.domains import Choice, Const, Integer, Real
from hypistasis.geno import random_geno


rng = np.random.default_rng(42)


# Define a schema matching scikit-learn's `SGDClassifier`.
schema = Schema()
schema["loss"] = Choice(("hinge", "modified_huber", "huber"))
schema["penalty"] = Choice(("elasticnet", "l2"), weights=(7, 1))
schema["alpha"] = Real.log_uniform(1e-5, 1e-2)
schema["l1_ratio"] = rules.Equals("penalty", "elasticnet", if_pass=Real(0.0, 1.0))
schema["learning_rate"] = rules.Equals(
    "loss",
    "hinge",
    if_pass=Const("pa1"),
    if_fail=Choice(("invscaling", "constant", "optimal")),
)
schema["eta0"] = rules.Equals("learning_rate", "optimal", if_fail=Real(0.01, 1.0))


# Freeze the schema, locking off editing and enabling genome decoding.
space = schema.freeze(strict=True)


# Generate a random genome (1D NumPy array), copy it, and mutate the copies.
geno = random_geno(space.size)
genos = np.tile(geno, (4, 1))
population = variation.gaussian_mut_pipeline(
    genos,
    p=0.4,
    sigma=0.3,
    min_k=1,
    rng=rng,
)


# Generate offspring from adjacent mutant genomes via crossover.
offspring = variation.crossover_pipeline(
    population[::2],
    population[1::2],
    p=0.5,
    symmetric=True,
    flatten="interleave",
    rng=rng,
)


# Decode keyword arguments from each genome.
for geno in offspring:
    print(space.pheno(geno))
```

## Installation

hypistasis is available on PyPI.

```
pip install hypistasis
```

```
uv add hypistasis
```
