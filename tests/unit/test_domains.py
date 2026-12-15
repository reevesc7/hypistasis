import pytest

from hypistasis import OMITTED
from hypistasis._sentinels import UNSET
from hypistasis.domains import BELOW_1, OMIT, Choice, Const, Integer, Real


@pytest.mark.parametrize("rng", [UNSET, None, 5077])
def test_omit_domain(rng):
    assert OMIT.decode(0.1) is OMITTED
    assert rng is not UNSET or OMIT.encode(OMITTED) == 0.5
    with pytest.raises(ValueError):
        OMIT.encode(123)


@pytest.mark.parametrize("rng", [UNSET, None, 5077])
def test_const_domain(rng):
    c = Const("adam")
    assert c.decode(0.9) == "adam"
    assert rng is not UNSET or c.encode("adam") == 0.5
    with pytest.raises(ValueError):
        c.encode("sgd")


class TestRealDomain:
    @pytest.mark.parametrize("factory", [
        lambda: Real(0.0, 10.0),
        lambda: Real.log_uniform(1e-3, 1e2),
        lambda: Real.normal(-5.0, 5.0, mu=0.0, sigma=2.0),
    ])
    @pytest.mark.parametrize("rng", [UNSET, None, 5077])
    def test_roundtrip_and_bounds(self, factory, rng):
        dom: Real = factory()
        assert dom.decode(0.0) == pytest.approx(dom.lo)
        assert dom.decode(1.0) == pytest.approx(dom.hi)
        for probe in [0.1, 0.35, 0.72, 0.99]:
            val = dom.decode(probe)
            assert dom.lo <= val <= dom.hi
            encoded = dom.encode(val, rng)
            assert 0.0 <= encoded < BELOW_1
            redecoded = dom.decode(encoded)
            assert redecoded == pytest.approx(val, rel=1e-6, abs=1e-6)

    def test_validation_and_degenerate_interval(self):
        with pytest.raises(ValueError, match="'hi' must be greater than or equal"):
            Real(5.0, 2.0)
        with pytest.raises(ValueError, match="No probability mass"):
            Real.normal(100.0, 101.0, mu=0.0, sigma=1.0)
        degenerate = Real(3.0, 3.0)
        assert degenerate.decode(0.2) == 3.0
        assert degenerate.encode(3.0) == 0.5
        with pytest.raises(ValueError):
            degenerate.encode(3.1)


class TestInteger:
    @pytest.mark.parametrize("factory", [
        lambda: Integer(1, 10),
        lambda: Integer.log_uniform(1, 100),
        lambda: Integer.normal(-3, 3, mu=0.0, sigma=1.5),
    ])
    @pytest.mark.parametrize("rng", [UNSET, None, 5077])
    def test_roundtrip(self, factory, rng):
        dom: Integer = factory()
        for target in range(dom.lo, dom.hi + 1):
            gene = dom.encode(target, rng)
            assert 0.0 <= gene < 1.0
            assert dom.decode(gene) == target
        with pytest.raises(ValueError):
            dom.encode(dom.lo - 1)
        with pytest.raises(ValueError):
            dom.encode(dom.hi + 1)

    def test_invalid_bounds(self):
        with pytest.raises(ValueError, match="'hi' must be greater than or equal"):
            Integer(4, 3)


class TestChoice:
    @pytest.mark.parametrize("rng", [UNSET, None, 5077])
    def test_unordered(self, rng):
        choices = ["a", "b", "c"]
        unordered = Choice(choices, ordinal=False)
        for c in choices:
            g = unordered.encode(c, rng)
            assert unordered.decode(g) == c

    def test_ordinal(self):
        ordinal = Choice(["a", "b", "c"], ordinal=True)
        assert ordinal.decode(0.0) == "a"
        assert ordinal.decode(0.5) == "b"
        assert ordinal.decode(0.99) == "c"

    @pytest.mark.parametrize("rng", [UNSET, None, 5077])
    def test_weighted(self, rng):
        weighted = Choice(["x", "y"], weights=[1.0, 3.0])
        encoded_x = weighted.encode("x", rng)
        encoded_y = weighted.encode("y", rng)
        assert weighted.decode(encoded_x) == "x"
        assert weighted.decode(encoded_y) == "y"

    def test_raises(self):
        with pytest.raises(ValueError, match="at least 1 choice"):
            Choice([])
        with pytest.raises(ValueError, match=">0.0"):
            Choice(["a", "b"], weights=[1.0, 0.0])
        with pytest.raises(ValueError, match="Length of `weights`"):
            Choice(["a", "b"], weights=[1.0])
