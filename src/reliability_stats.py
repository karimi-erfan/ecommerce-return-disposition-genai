"""
Reliability, exact confidence interval, and hypothesis-testing routines.

Implements the reference functions documented in Appendix C and Sections 3.6,
4.1-4.4, and 4.8 of Karimi (2026). Uses NumPy/SciPy when installed and falls
back to deterministic pure-Python implementations so the test suite runs in
minimal environments without compiled dependencies.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

try:
    import numpy as _np
except ImportError:  # pragma: no cover - fallback path
    _np = None

try:
    from scipy.stats import beta as _scipy_beta
    from scipy.stats import fisher_exact as _scipy_fisher_exact
except ImportError:  # pragma: no cover - fallback path
    _scipy_beta = None
    _scipy_fisher_exact = None

LABELS: List[str] = ["Resellable", "Minor Damage", "Severe Damage"]
_LABEL_TO_IDX: Dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
_N_LABELS: int = len(LABELS)


def _validate_confusion_matrix(matrix: Sequence[Sequence[int]]) -> None:
    """Validate that a confusion matrix has shape 3x3 and non-negative integer counts."""
    if len(matrix) != _N_LABELS or any(len(row) != _N_LABELS for row in matrix):
        raise ValueError(f"Confusion matrix must have shape {_N_LABELS}x{_N_LABELS}.")
    for row in matrix:
        for count in row:
            if int(count) != count or count < 0:
                raise ValueError("Confusion matrix counts must be non-negative integers.")


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Cohen's kappa for two equal-length sequences of categorical labels."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Label sequences must have identical length.")
    n = len(labels_a)
    if n == 0:
        raise ValueError("Label sequences must not be empty.")
    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    observed = agree / n
    expected = sum(
        (counts_a.get(label, 0) / n) * (counts_b.get(label, 0) / n)
        for label in LABELS
    )
    return (observed - expected) / (1.0 - expected) if expected != 1.0 else float("nan")


def _kappa_from_counts_matrix(counts: Sequence[float], n: int) -> float:
    """Compute Cohen's kappa from a flattened 3x3 joint count array."""
    row_totals = [
        counts[0] + counts[1] + counts[2],
        counts[3] + counts[4] + counts[5],
        counts[6] + counts[7] + counts[8],
    ]
    col_totals = [
        counts[0] + counts[3] + counts[6],
        counts[1] + counts[4] + counts[7],
        counts[2] + counts[5] + counts[8],
    ]
    observed = (counts[0] + counts[4] + counts[8]) / n
    expected = sum((row_totals[i] / n) * (col_totals[i] / n) for i in range(_N_LABELS))
    return (observed - expected) / (1.0 - expected) if expected != 1.0 else float("nan")


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile matching NumPy's default method."""
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty sequence.")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (q / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def bootstrap_kappa_ci(
    labels_a: Sequence[str],
    labels_b: Sequence[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """95% percentile bootstrap confidence interval for Cohen's kappa (Appendix C)."""
    n = len(labels_a)
    if n == 0 or len(labels_b) != n:
        raise ValueError("Label sequences must be non-empty and equal length.")
    point = cohens_kappa(labels_a, labels_b)

    if _np is not None:
        rng = _np.random.default_rng(seed)
        arr_a = _np.array([_LABEL_TO_IDX[label] for label in labels_a], dtype=_np.int64)
        arr_b = _np.array([_LABEL_TO_IDX[label] for label in labels_b], dtype=_np.int64)
        pair_codes = arr_a * _N_LABELS + arr_b
        boots = _np.empty(n_boot, dtype=_np.float64)
        for i in range(n_boot):
            sample_idx = rng.integers(0, n, size=n)
            counts = _np.bincount(pair_codes[sample_idx], minlength=_N_LABELS * _N_LABELS)
            boots[i] = _kappa_from_counts_matrix(counts, n)
        lower, upper = _np.percentile(boots, [2.5, 97.5])
        return float(point), float(lower), float(upper)

    pair_idx = [_LABEL_TO_IDX[a] * _N_LABELS + _LABEL_TO_IDX[b] for a, b in zip(labels_a, labels_b)]
    py_rng = random.Random(seed)
    py_boots: List[float] = []
    for _ in range(n_boot):
        counts_py = [0] * (_N_LABELS * _N_LABELS)
        for _ in range(n):
            counts_py[pair_idx[py_rng.randrange(n)]] += 1
        py_boots.append(_kappa_from_counts_matrix(counts_py, n))
    py_boots.sort()
    return point, _percentile(py_boots, 2.5), _percentile(py_boots, 97.5)


def mcnemar_test(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
) -> Tuple[float, float, int, int]:
    """
    Continuity-corrected McNemar test on paired binary correctness outcomes.

    Returns (chi2_stat, p_value, b_a_only_correct, c_b_only_correct).
    """
    if len(correct_a) != len(correct_b):
        raise ValueError("Paired correctness vectors must have identical length.")
    b = sum(1 for a, c in zip(correct_a, correct_b) if a and not c)
    c = sum(1 for a, c in zip(correct_a, correct_b) if not a and c)
    return mcnemar_from_counts(b, c)


def mcnemar_from_counts(b: int, c: int) -> Tuple[float, float, int, int]:
    """Continuity-corrected McNemar chi-square and exact chi-square(df=1) p-value."""
    if b < 0 or c < 0:
        raise ValueError("Discordant counts must be non-negative.")
    if b + c == 0:
        return 0.0, 1.0, b, c
    chi2 = (max(0, abs(b - c) - 1) ** 2) / (b + c)
    # For df=1, P(Chi2 >= x) = erfc(sqrt(x / 2))
    p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return chi2, p_value, b, c


def exact_paired_binomial_test(b: int, c: int) -> float:
    """
    Two-sided exact paired sign/binomial test on discordant counts (Section 3.6).

    For the 36 damaged reviews where GenAI missed 0 and Legacy NLP missed 18
    (b = 18, c = 0), returns 2 * (0.5 ** 18) = 7.63e-06.
    """
    if b < 0 or c < 0:
        raise ValueError("Discordant counts must be non-negative.")
    n = b + c
    if n == 0:
        return 1.0
    tail_k = min(b, c)
    one_sided = sum(math.comb(n, k) for k in range(0, tail_k + 1)) / (2 ** n)
    return min(1.0, 2.0 * one_sided)


def bootstrap_pdv_cost_gap(
    review_ids: Sequence[int],
    human: Dict[int, str],
    method_a: Dict[int, str],
    method_b: Dict[int, str],
    floor_cost: float = 13.25,
    n_boot: int = 5000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    95% percentile bootstrap CI for the missed-damage PDV cost gap (Appendix C).

    Computes cost(method_b) - cost(method_a) across n_boot resamples of the
    evaluation sample, where each damaged item misclassified as Resellable
    incurs floor_cost (USD 13.25 at USD 50 average item value and 26.5% Optoro
    return-processing share).
    """

    def missed_damage_cost(ids_subset: Iterable[int], pred: Dict[int, str]) -> float:
        n_missed = sum(
            1
            for i in ids_subset
            if human[int(i)] != "Resellable" and pred[int(i)] == "Resellable"
        )
        return n_missed * floor_cost

    n = len(review_ids)
    if n == 0:
        raise ValueError("review_ids must not be empty.")
    diffs: List[float] = []

    if _np is not None:
        rng = _np.random.default_rng(seed)
        item_diff = _np.array(
            [
                (
                    (
                        1
                        if human[int(i)] != "Resellable" and method_b[int(i)] == "Resellable"
                        else 0
                    )
                    - (
                        1
                        if human[int(i)] != "Resellable" and method_a[int(i)] == "Resellable"
                        else 0
                    )
                )
                * floor_cost
                for i in review_ids
            ],
            dtype=_np.float64,
        )
        idx = rng.integers(0, n, size=(n_boot, n))
        diffs_arr = item_diff[idx].sum(axis=1)
        return (
            float(diffs_arr.mean()),
            float(_np.percentile(diffs_arr, 2.5)),
            float(_np.percentile(diffs_arr, 97.5)),
        )

    py_rng = random.Random(seed)
    for _ in range(n_boot):
        sample = [review_ids[py_rng.randrange(n)] for _ in range(n)]
        diffs.append(missed_damage_cost(sample, method_b) - missed_damage_cost(sample, method_a))
    diffs.sort()
    mean_val = sum(diffs) / len(diffs)
    return mean_val, _percentile(diffs, 2.5), _percentile(diffs, 97.5)


def fisher_missed_damage_test(
    genai_missed: int,
    genai_total: int,
    nlp_missed: int,
    nlp_total: int,
) -> Tuple[float, float]:
    """
    Two-sided Fisher's exact test on missed-damage counts (Appendix C, Section 4.4).
    """
    if not (0 <= genai_missed <= genai_total) or not (0 <= nlp_missed <= nlp_total):
        raise ValueError("Missed counts must lie between 0 and their respective totals.")
    a = genai_missed
    b = genai_total - genai_missed
    c = nlp_missed
    d = nlp_total - nlp_missed

    if _scipy_fisher_exact is not None:
        odds_ratio, p_val = _scipy_fisher_exact([[a, b], [c, d]], alternative="two-sided")
        return float(odds_ratio), float(p_val)

    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2

    def hypergeom_prob(x: int) -> float:
        return (math.comb(row1, x) * math.comb(row2, col1 - x)) / math.comb(total, col1)

    p_obs = hypergeom_prob(a)
    lo = max(0, col1 - row2)
    hi = min(row1, col1)
    p_val = sum(
        p for x in range(lo, hi + 1) if (p := hypergeom_prob(x)) <= p_obs * (1.0 + 1e-12)
    )
    odds_ratio = (
        0.0 if (b * c == 0 and a * d == 0) else ((a * d) / (b * c) if b * c != 0 else float("inf"))
    )
    return odds_ratio, min(1.0, p_val)


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Lentz continued-fraction evaluation of I_x(a, b) for Clopper-Pearson CIs."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _regularized_incomplete_beta(b, a, 1.0 - x)

    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a

    tiny = 1e-30
    eps = 1e-14
    f = tiny
    c_cf = f
    d_cf = 0.0
    for m in range(0, 200):
        if m == 0:
            num = 1.0
        elif m % 2 == 1:
            k = (m - 1) // 2 + 1
            num = -(a + k - 1.0) * (a + b + k - 1.0) * x / ((a + 2.0 * k - 2.0) * (a + 2.0 * k - 1.0))
        else:
            k = m // 2
            num = k * (b - k) * x / ((a + 2.0 * k - 1.0) * (a + 2.0 * k))

        d_cf = 1.0 + num * d_cf
        if abs(d_cf) < tiny:
            d_cf = tiny
        d_cf = 1.0 / d_cf

        c_cf = 1.0 + num / c_cf
        if abs(c_cf) < tiny:
            c_cf = tiny

        delta = c_cf * d_cf
        f *= delta
        if abs(delta - 1.0) < eps:
            break
    return front * f


def _beta_ppf(target: float, a: float, b: float) -> float:
    """Bisection inverse of regularized incomplete beta for exact binomial CIs."""
    if _scipy_beta is not None:
        return float(_scipy_beta.ppf(target, a, b))
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _regularized_incomplete_beta(a, b, mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval (Table 4.9)."""
    if not (0 <= k <= n) or n <= 0:
        raise ValueError("Invalid binomial counts.")
    lower = 0.0 if k == 0 else _beta_ppf(alpha / 2.0, float(k), float(n - k + 1))
    upper = 1.0 if k == n else _beta_ppf(1.0 - alpha / 2.0, float(k + 1), float(n - k))
    return lower, upper


def expand_confusion_matrix(matrix: Sequence[Sequence[int]]) -> Tuple[List[str], List[str]]:
    """Expand a 3x3 confusion matrix (rows = consensus, cols = predicted) into paired label lists."""
    _validate_confusion_matrix(matrix)
    y_true: List[str] = []
    y_pred: List[str] = []
    for r_idx, row in enumerate(matrix):
        for c_idx, count in enumerate(row):
            y_true.extend([LABELS[r_idx]] * int(count))
            y_pred.extend([LABELS[c_idx]] * int(count))
    return y_true, y_pred


def screening_metrics_from_matrix(matrix: Sequence[Sequence[int]]) -> Dict[str, float]:
    """
    Compute Table 4.10 binary screening metrics when Minor/Severe predictions
    are routed to human inspection and Resellable predictions are fast-tracked.
    """
    _validate_confusion_matrix(matrix)
    resellable_true_resellable_pred = matrix[0][0]
    false_alarms = matrix[0][1] + matrix[0][2]
    total_resellable = sum(matrix[0])

    missed_damage = matrix[1][0] + matrix[2][0]
    true_damaged_flagged = (matrix[1][1] + matrix[1][2]) + (matrix[2][1] + matrix[2][2])
    total_damaged = sum(matrix[1]) + sum(matrix[2])

    total_n = total_resellable + total_damaged
    total_flagged = false_alarms + true_damaged_flagged
    total_pred_resellable = resellable_true_resellable_pred + missed_damage

    if total_resellable == 0 or total_damaged == 0:
        raise ValueError("Both Resellable and Damaged ground-truth totals must be > 0.")

    return {
        "sensitivity": true_damaged_flagged / total_damaged,
        "specificity": resellable_true_resellable_pred / total_resellable,
        "missed_damage_rate": missed_damage / total_damaged,
        "false_alarm_rate": false_alarms / total_resellable,
        "damaged_share_in_pred_resellable": (
            missed_damage / total_pred_resellable if total_pred_resellable else 0.0
        ),
        "flagged_share": total_flagged / total_n,
        "ppv_damaged_among_flagged": (
            true_damaged_flagged / total_flagged if total_flagged else 0.0
        ),
        "missed_damage_count": float(missed_damage),
        "false_alarm_count": float(false_alarms),
        "flagged_count": float(total_flagged),
    }
