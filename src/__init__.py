"""Replication package for Karimi (2026) MSc thesis on e-commerce return disposition."""

from .legacy_nlp_baseline import KEYWORD_VARIANTS, classify_batch_legacy_nlp, classify_legacy_nlp
from .pdv_model import (
    compute_pdv_sensitivity,
    compute_weighted_error_costs,
    illustrative_unnecessary_disposal_co2,
    repeat_return_cost_floor,
    round_half_up,
)
from .reliability_stats import (
    LABELS,
    bootstrap_kappa_ci,
    bootstrap_pdv_cost_gap,
    clopper_pearson_ci,
    cohens_kappa,
    exact_paired_binomial_test,
    expand_confusion_matrix,
    fisher_missed_damage_test,
    mcnemar_from_counts,
    mcnemar_test,
    screening_metrics_from_matrix,
)

__all__ = [
    "LABELS",
    "KEYWORD_VARIANTS",
    "bootstrap_kappa_ci",
    "bootstrap_pdv_cost_gap",
    "classify_batch_legacy_nlp",
    "classify_legacy_nlp",
    "clopper_pearson_ci",
    "cohens_kappa",
    "compute_pdv_sensitivity",
    "compute_weighted_error_costs",
    "exact_paired_binomial_test",
    "expand_confusion_matrix",
    "fisher_missed_damage_test",
    "illustrative_unnecessary_disposal_co2",
    "mcnemar_from_counts",
    "mcnemar_test",
    "repeat_return_cost_floor",
    "round_half_up",
    "screening_metrics_from_matrix",
]
