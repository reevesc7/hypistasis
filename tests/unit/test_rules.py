from types import MappingProxyType
import pytest

from hypistasis import OMITTED
from hypistasis.domains import Choice, Const, Integer, OMIT, Real
from hypistasis.rules import (
    AllSet,
    Always,
    AnySet,
    Equals,
    FirstOr,
    Func,
    In,
    InRange,
)


def proxy(data: dict) -> MappingProxyType:
    return MappingProxyType(data)


def test_always_rule():
    dom = Real(0.0, 1.0)
    rule = Always(dom)
    assert rule.get_parents() == ()
    assert rule(proxy({})) is dom
    assert rule.replace(domain=Const(5)) == Always(Const(5))


def test_func_rule_positional_and_keyword_parents():
    def build_domain(mode, *, scale=OMITTED):
        if mode == "linear":
            return Real(0.0, 1.0 if scale is OMITTED else scale)
        return Const("fixed")
    rule = Func(build_domain, parents=("mode",), kw_parents={"scale": "lr_scale"})
    assert rule.get_parents() == ("mode", "lr_scale")
    d1 = rule(proxy({"mode": "linear"}))
    assert isinstance(d1, Real) and d1.hi == 1.0
    d2 = rule(proxy({"mode": "linear", "lr_scale": 10.0}))
    assert isinstance(d2, Real) and d2.hi == 10.0


def test_first_or_rule():
    fallback = Integer(1, 5)
    rule = FirstOr(parents=("p1", "p2"), domain=fallback)
    assert rule.get_parents() == ("p1", "p2")
    assert rule(proxy({})) is fallback
    assert rule(proxy({"p1": OMITTED, "p2": 42})) == Const(42)
    assert rule(proxy({"p1": "first", "p2": "second"})) == Const("first")


def test_in_rule():
    in_rule = In("opt", {"adam", "sgd"}, if_pass=Real(1e-4, 1e-1), if_fail=OMIT)
    assert in_rule.get_parents() == ("opt",)
    assert isinstance(in_rule(proxy({"opt": "adam"})), Real)
    assert in_rule(proxy({"opt": "rmsprop"})) is OMIT
    assert in_rule(proxy({})) is OMIT


def test_equals_rule():
    eq_rule = Equals("use_dropout", True, if_pass=Real(0.0, 0.5), if_fail=Const(0.0))
    assert eq_rule.get_parents() == ("use_dropout",)
    assert isinstance(eq_rule(proxy({"use_dropout": True})), Real)
    assert eq_rule(proxy({"use_dropout": False})) == Const(0.0)


def test_in_range_rule_warns_when_parent_omitted():
    rule = InRange(
        "depth",
        lo=2,
        hi=8,
        if_pass=Choice(["relu", "gelu"]),
        if_fail=Const("tanh"),
    )
    assert rule.get_parents() == ("depth",)
    assert isinstance(rule(proxy({"depth": 4})), Choice)
    assert rule(proxy({"depth": 10})) == Const("tanh")
    with pytest.warns(UserWarning, match="treated as failing"):
        assert rule(proxy({})) == Const("tanh")


def test_all_set_rule():
    all_rule = AllSet(["a", "b"], if_pass=Const("both"), if_fail=OMIT)
    assert all_rule.get_parents() == ("a", "b")
    assert all_rule(proxy({"a": 1, "b": 2})) == Const("both")
    assert all_rule(proxy({"a": 1})) is OMIT


def test_any_set_rule():
    any_rule = AnySet(["a", "b"], if_pass=Const("at_least_one"), if_fail=Const(None))
    assert any_rule.get_parents() == ("a", "b")
    assert any_rule(proxy({"a": 1})) == Const("at_least_one")
    assert any_rule(proxy({})) == Const(None)
