from importlib.metadata import PackageNotFoundError, version

from ._types import (
    OMITTED,
    UNSET,
    OmittedT,
    UnsetT,
    Geno,
    GenoLike,
    Mask,
    Pheno,
    PhenoProxy,
    FrozenPheno,
    ToRng,
    SupportsEqNe,
    SupportsRichComparison,
)


__all__ = [
    "OMITTED",
    "UNSET",
    "OmittedT",
    "UnsetT",
    "Geno",
    "GenoLike",
    "Mask",
    "Pheno",
    "PhenoProxy",
    "FrozenPheno",
    "ToRng",
    "SupportsEqNe",
    "SupportsRichComparison",
]


try:
    __version__ = version("hypistasis")
except PackageNotFoundError:
    __version__ = "0.0.0"
