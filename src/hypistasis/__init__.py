from importlib.metadata import PackageNotFoundError, version

from ._types import (
    Geno,
    GenoLike,
    Mask,
    Pheno,
    PhenoProxy,
    FrozenPheno,
    ToRng,
    SupportsEqNe,
    SupportsRichComparison,
    OmittedT,
    OMITTED,
)


__all__ = [
    "Geno",
    "GenoLike",
    "Mask",
    "Pheno",
    "PhenoProxy",
    "FrozenPheno",
    "ToRng",
    "SupportsEqNe",
    "SupportsRichComparison",
    "OmittedT",
    "OMITTED",
]


try:
    __version__ = version("hypistasis")
except PackageNotFoundError:
    __version__ = "0.0.0"
