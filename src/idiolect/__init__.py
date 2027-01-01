"""Factorized register-conditioned authorship representations from AI-contaminated corpora."""

from idiolect.contamination import (
    AuthenticityReport,
    CorpusSample,
    FilteredCorpus,
    assess_authenticity,
    filter_contaminated_corpus,
)
from idiolect.evaluation import (
    ArmMetrics,
    BenchmarkReport,
    run_synthetic_cross_register_benchmark,
)
from idiolect.factorization import FactorizedIdiolectModel
from idiolect.stylometry import (
    FEATURE_NAMES,
    REGISTER_NAMES,
    RegisterName,
    StylometricVector,
    extract_prose,
    extract_stylometric_vector,
)

__all__ = [
    "FEATURE_NAMES",
    "REGISTER_NAMES",
    "ArmMetrics",
    "AuthenticityReport",
    "BenchmarkReport",
    "CorpusSample",
    "FactorizedIdiolectModel",
    "FilteredCorpus",
    "RegisterName",
    "StylometricVector",
    "assess_authenticity",
    "extract_prose",
    "extract_stylometric_vector",
    "filter_contaminated_corpus",
    "run_synthetic_cross_register_benchmark",
]
