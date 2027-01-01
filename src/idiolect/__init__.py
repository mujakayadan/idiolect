"""Factorized register-conditioned authorship representations from AI-contaminated corpora."""

from idiolect.contamination import (
    AuthenticityReport,
    CorpusSample,
    FilteredCorpus,
    assess_authenticity,
    filter_contaminated_corpus,
)
from idiolect.corpora import (
    MultiRegisterCorpus,
    load_authbench_crosslingual,
    load_beemo_contamination,
    load_crossnews,
    load_mac_en,
    load_mage_contamination,
)
from idiolect.evaluation import (
    ArmMetrics,
    BenchmarkReport,
    CrossLingualResult,
    MultiSeedArmMetrics,
    RealBenchmarkReport,
    evaluate_cross_lingual_pairs,
    evaluate_multi_register_corpus,
    run_real_ablations,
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
    median_vector,
)

__all__ = [
    "FEATURE_NAMES",
    "REGISTER_NAMES",
    "ArmMetrics",
    "AuthenticityReport",
    "BenchmarkReport",
    "CorpusSample",
    "CrossLingualResult",
    "FactorizedIdiolectModel",
    "FilteredCorpus",
    "MultiRegisterCorpus",
    "MultiSeedArmMetrics",
    "RealBenchmarkReport",
    "RegisterName",
    "StylometricVector",
    "assess_authenticity",
    "evaluate_cross_lingual_pairs",
    "evaluate_multi_register_corpus",
    "extract_prose",
    "extract_stylometric_vector",
    "filter_contaminated_corpus",
    "load_authbench_crosslingual",
    "load_beemo_contamination",
    "load_crossnews",
    "load_mac_en",
    "load_mage_contamination",
    "median_vector",
    "run_real_ablations",
    "run_synthetic_cross_register_benchmark",
]
