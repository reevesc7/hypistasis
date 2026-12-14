"""Conditional search spaces for evolutionary optimization."""


from importlib.metadata import PackageNotFoundError, version

from . import domains, rules, typing
from ._schema import Gene, FrozenSchema, Schema, hidden
from ._sentinels import OMITTED


__all__ = [
    "domains",
    "rules",
    "typing",
    "Gene",
    "FrozenSchema",
    "Schema",
    "hidden",
    "OMITTED",
]


for _cls in (Gene, Schema, FrozenSchema):
    _cls.__module__ = __name__


try:
    __version__ = version("hypistasis")
except PackageNotFoundError:
    __version__ = "0.0.0"
