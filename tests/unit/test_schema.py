import pickle

import pytest

from hypistasis import FrozenSchema, Schema, hidden
from hypistasis.domains import Choice, Const, Integer, OMIT, Real
from hypistasis.rules import Equals, In


def sample_schema() -> Schema:
    s = Schema()
    s["model"] = Choice(["mlp", "cnn"])
    s["conv_layers"] = In("model", {"cnn"}, if_pass=Integer(1, 4), if_fail=OMIT)
    s["kernel_size"] = Equals("model", "cnn", if_pass=Choice([3, 5]), if_fail=OMIT)
    s["lr"] = Real.log_uniform(1e-4, 1e-1)
    return s


def test_schema_mutation_and_freeze():
    s = sample_schema()
    assert s.size == 4
    assert list(s.keys()) == ["model", "conv_layers", "kernel_size", "lr"]
    s.mod_rule("lr", domain=Real(0.01, 0.05))
    assert getattr(s["lr"].rule, "domain") == Real(0.01, 0.05)
    s.mod_gene("kernel_size", hidden=True)
    assert s["kernel_size"].hidden is True


def test_schema_freeze():
    s = sample_schema()
    frozen = s.freeze(strict=True)
    assert isinstance(frozen, FrozenSchema)
    assert frozen.size == 4
    assert "model" in frozen.topo_order
    assert frozen.topo_order.index("model") < frozen.topo_order.index("conv_layers")


class TestFrozenSchema:
    def test_topo_order(self):
        frozen = sample_schema().freeze(strict=True)
        assert frozen.topo_order == ("model", "lr", "conv_layers", "kernel_size")

    def test_pheno_explain(self):
        frozen = sample_schema().freeze(strict=True)
        geno = frozen.geno_from({
            "model": "cnn",
            "conv_layers": 3,
            "kernel_size": 5,
            "lr": 0.01,
        })
        pheno = frozen.pheno(geno)
        assert pheno["model"] == "cnn"
        assert pheno["conv_layers"] == 3
        assert pheno["kernel_size"] == 5
        assert pheno["lr"] == pytest.approx(0.01, rel=1e-6)
        explained = frozen.explain(geno)
        assert set(explained.keys()) == {"model", "conv_layers", "kernel_size", "lr"}
        assert explained["conv_layers"].value == 3

    def test_random(self):
        frozen = sample_schema().freeze(strict=True)
        g_rand, p_rand = frozen.random(rng=42)
        assert g_rand.shape == (4,)
        assert "model" in p_rand

    def test_geno_from(self):
        frozen = sample_schema().freeze(strict=True)
        # Invalid phenotype: kernel_size set while model is 'mlp'
        # (kernel_size should be OMITTED)
        with pytest.raises(ValueError, match="must be 'OMITTED'"):
            frozen.geno_from({"model": "mlp", "kernel_size": 3, "lr": 0.01})

    def test_picklable(self):
        frozen = sample_schema().freeze()
        pkl = pickle.dumps(frozen)
        unpkl = pickle.loads(pkl)
        assert type(unpkl) is FrozenSchema
        assert frozen == unpkl


def test_schema_freeze_strict_vs_warning_checks():
    # Missing parent
    s_missing = Schema(rules={"child": Equals("missing_parent", 1)})
    with pytest.warns(UserWarning, match="Missing parents"):
        s_missing.freeze(strict=False)
    with pytest.raises(KeyError, match="Missing parents"):
        s_missing.freeze(strict=True)
    # Dead hidden gene (hidden=True, never referenced as a parent)
    s_dead = Schema()
    s_dead["orphan"] = hidden(Const(123))
    with pytest.warns(UserWarning, match="Dead genes"):
        s_dead.freeze(strict=False)
    with pytest.raises(ValueError, match="Dead genes"):
        s_dead.freeze(strict=True)


def test_hidden_gene_included_only_when_requested():
    s = Schema()
    s["tag"] = hidden(Const("internal_tag"))
    s["public"] = Real(0.0, 1.0)
    with pytest.warns(UserWarning, match="Dead genes"):
        frozen = s.freeze(strict=False)
    geno = frozen.geno_from({"public": 0.5})
    assert "tag" not in frozen.pheno(geno)
    assert frozen.pheno(geno, include_hidden=True)["tag"] == "internal_tag"
