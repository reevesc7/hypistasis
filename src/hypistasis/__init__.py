# hypistasis - Conditional search spaces for evolutionary optimization
# Copyright (C) 2026  Chris Reeves
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this program.
# If not, see <https://www.gnu.org/licenses/>.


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
