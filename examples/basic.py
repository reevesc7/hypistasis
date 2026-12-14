import pickle
import numpy as np
from hypistasis import variation, FrozenSchema, Schema, hidden
from hypistasis.typing import FrozenPheno, Geno, ToRng
from hypistasis.dedup import freeze
from hypistasis.domains import Choice, Const, Integer, Real
from hypistasis.geno import random_geno
from hypistasis.rules import AllSet, Equals, FirstOr, InRange


REPS = 8


def init_schema() -> Schema:
    schema = Schema()
    schema["kernel"] = Choice(("poly", "rbf"), weights=(2.0, 1.0))
    schema["degree"] = Equals("kernel", "poly", if_pass=Integer(2, 4))
    schema["all_set"] = hidden(AllSet(("kernel", "degree"), if_pass=Const(True)))
    schema["all_set_or_real"] = FirstOr(("all_set",), Real.log_uniform(1e-3, 1.0))
    schema["range_conditional"] = hidden(
        InRange("not_present", 0, 10, if_pass=Const("passed"))
    )
    schema["normal_real"] = Integer.normal(-10, 10, sigma=2)
    return schema


def pkl(schema: FrozenSchema) -> None:
    print("PKL --------")
    pkl = pickle.dumps(schema)
    unpkl = pickle.loads(pkl)
    assert type(unpkl) is FrozenSchema
    assert schema == unpkl
    for name, gene in unpkl._genes.items():
        print(f"{name}:")
        print(f"    rule: {gene.rule}")
        print(f"    hide: {gene.hidden}")


def multi_geno(schema: FrozenSchema, rng: ToRng = None) -> None:
    print("MULTI --------")
    rng = np.random.default_rng(rng)
    pheno_set = set()
    genos = random_geno(schema.size, REPS, rng)
    print(genos)
    for geno in genos:
        pheno = schema.pheno(geno)
        pheno_set.add(freeze(pheno))
        print(pheno)
    print("PHENO_SET:", len(pheno_set))


def loop_random(schema: FrozenSchema, rng: ToRng = None) -> None:
    print("LOOP --------")
    rng = np.random.default_rng(rng)
    pheno_set = set()
    genos: list[Geno] = []
    phenos: list[FrozenPheno] = []
    for _ in range(REPS):
        geno, pheno = schema.random(rng=rng)
        pheno_set.add(freeze(pheno))
        genos.append(geno)
        phenos.append(pheno)
    print(np.stack(genos))
    for pheno in phenos:
        print(pheno)
    print("PHENO_SET:", len(pheno_set))


def mutate(schema: FrozenSchema, rng: ToRng = None) -> None:
    print("MUTATE --------")
    rng = np.random.default_rng(rng)
    pheno_set = set()
    genos: list[Geno] = []
    phenos: list[FrozenPheno] = []
    geno, pheno = schema.random(rng=rng)
    pheno_set.add(freeze(pheno))
    genos.append(geno)
    phenos.append(pheno)
    for _ in range(REPS):
        geno = variation.gaussian_mut_pipeline(geno, 0.5, 0.5, min_k=1, rng=rng)
        pheno = schema.pheno(geno)
        pheno_set.add(freeze(pheno))
        genos.append(geno)
        phenos.append(pheno)
    print(np.stack(genos))
    for pheno in phenos:
        print(pheno)
    print("PHENO_SET:", len(pheno_set))


def multi_mutate(schema: FrozenSchema, rng: ToRng = None) -> None:
    print("MULTI MUTATE --------")
    rng = np.random.default_rng(rng)
    pheno_set = set()
    geno = random_geno(schema.size, rng=rng)
    print(geno)
    print("---")
    genos = np.stack([geno] * REPS)
    genos = variation.gaussian_mut_pipeline(genos, 0.5, 0.5, min_k=1, rng=rng)
    print(genos)
    for geno in genos:
        pheno = schema.pheno(geno)
        pheno_set.add(freeze(pheno))
        print(pheno)
    print("PHENO_SET:", len(pheno_set))


def crossover(schema: FrozenSchema, rng: ToRng = None) -> None:
    print("CROSSOVER --------")
    rng = np.random.default_rng(rng)
    geno_1 = random_geno(schema.size, rng=rng)
    print(geno_1)
    geno_2 = random_geno(schema.size, rng=rng)
    print(geno_2)
    offspring_genos = variation.crossover_pipeline(
        geno_1,
        geno_2,
        p=0.5,
        min_k=1,
        symmetric=True,
        rng=rng,
    )
    print(offspring_genos)


def multi_crossover(schema: FrozenSchema, rng: ToRng = None) -> None:
    print("MULTI CROSSOVER --------")
    rng = np.random.default_rng(rng)
    genos = random_geno(schema.size, REPS, rng=rng)
    print(genos)
    offspring_genos = variation.crossover_pipeline(
        genos[::2],
        genos[1::2],
        p=0.5,
        min_k=1,
        symmetric=True,
        flatten=variation.FlattenOp.INTERLEAVE,
        rng=rng,
    )
    print(offspring_genos)


def main():
    rng = np.random.default_rng(502)
    schema = init_schema().freeze()
    pkl(schema)
    print()
    multi_geno(schema, rng)
    print()
    loop_random(schema, rng)
    print()
    mutate(schema, rng)
    print()
    multi_mutate(schema, rng)
    print()
    crossover(schema, rng)
    print()
    multi_crossover(schema, rng)


if __name__ == "__main__":
    main()
