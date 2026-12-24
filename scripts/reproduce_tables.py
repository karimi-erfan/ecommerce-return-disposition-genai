#!/usr/bin/env python3
"""
Reproduce the empirical reliability, exact confidence interval, screening,
and Predictive Disposition Value (PDV) tables reported in Chapter 4 of Karimi (2026).

If `data/annotations_340.csv` (or `--annotations <path>`) is present, recomputes
row-level metrics directly from the 340 paired annotations (no raw Kaggle text
required). Pass `--kaggle-csv <path>` to join the external Kaggle CSV locally via
`kaggle_row_index`, verify exact parity with stored `legacy_nlp` labels, and
re-run Legacy NLP keyword sensitivity variants A-E from raw review text.
Otherwise falls back to `data/verified_thesis_tables.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.legacy_nlp_baseline import (
    KEYWORD_VARIANTS,
    classify_batch_legacy_nlp,
    classify_legacy_nlp,
)
from src.pdv_model import (
    compute_pdv_sensitivity,
    compute_weighted_error_costs,
    illustrative_unnecessary_disposal_co2,
    round_half_up,
)
from src.reliability_stats import (
    bootstrap_kappa_ci,
    clopper_pearson_ci,
    cohens_kappa,
    exact_paired_binomial_test,
    expand_confusion_matrix,
    fisher_missed_damage_test,
    mcnemar_from_counts,
    mcnemar_test,
    screening_metrics_from_matrix,
)

DEFAULT_ANNOTATIONS_CSV = REPO_ROOT / "data" / "annotations_340.csv"
TABLES_JSON = REPO_ROOT / "data" / "verified_thesis_tables.json"
SAMPLE_CSV = REPO_ROOT / "data" / "appendix_b_sample.csv"
LABELS: Tuple[str, ...] = ("Resellable", "Minor Damage", "Severe Damage")
DEPT_ORDER: Tuple[str, ...] = ("Tops", "Dresses", "Bottoms", "Intimate", "Jackets", "Trend")


def _raw_agreement_pct(labels_a: List[str], labels_b: List[str]) -> float:
    return (sum(1 for a, b in zip(labels_a, labels_b) if a == b) / len(labels_a)) * 100.0


def _confusion_matrix(y_true: List[str], y_pred: List[str]) -> List[List[int]]:
    label_idx = {label: i for i, label in enumerate(LABELS)}
    mat = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for t, p in zip(y_true, y_pred):
        mat[label_idx[t]][label_idx[p]] += 1
    return mat


def _load_kaggle_reviews(kaggle_csv: Path) -> Dict[int, str]:
    """Load 0-based Kaggle row index -> Review Text mapping from local CSV."""
    with kaggle_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        reviews: Dict[int, str] = {}
        for idx, row in enumerate(reader):
            raw_idx = (row.get("") or "").strip()
            row_idx = int(raw_idx) if raw_idx != "" else idx
            reviews[row_idx] = (row.get("Review Text") or "").strip()
    return reviews


def _print_error_and_cost_sections(
    genai_mat: List[List[int]],
    nlp_mat: List[List[int]],
    chi2: float,
    p_mc: float,
    b: int,
    c: int,
) -> None:
    total_resellable = sum(genai_mat[0])
    total_damaged = sum(genai_mat[1]) + sum(genai_mat[2])
    genai_missed = genai_mat[1][0] + genai_mat[2][0]
    nlp_missed = nlp_mat[1][0] + nlp_mat[2][0]
    genai_fa = genai_mat[0][1] + genai_mat[0][2]
    nlp_fa = nlp_mat[0][1] + nlp_mat[0][2]
    genai_false_severe = genai_mat[0][2]
    nlp_false_severe = nlp_mat[0][2]

    print("\n=== 2. Paired McNemar & Exact Binomial Tests (Sections 3.6 & 4.3) ===")
    print(
        f"Overall accuracy (McNemar):   GenAI-only = {b}, NLP-only = {c} -> "
        f"chi2 = {round_half_up(chi2, 2):.2f}, p = {p_mc:.3f}"
    )
    nlp_missed_only = max(0, nlp_missed - genai_missed)
    genai_missed_only = max(0, genai_missed - nlp_missed)
    p_binom = exact_paired_binomial_test(nlp_missed_only, genai_missed_only)
    print(
        f"Damaged items paired sign:    NLP-missed-only = {nlp_missed_only}, "
        f"GenAI-missed-only = {genai_missed_only} -> exact p = {p_binom:.2e}"
    )

    _, p_fisher = fisher_missed_damage_test(
        genai_missed=genai_missed,
        genai_total=total_damaged,
        nlp_missed=nlp_missed,
        nlp_total=total_damaged,
    )
    ci_g_miss = clopper_pearson_ci(genai_missed, total_damaged)
    ci_n_miss = clopper_pearson_ci(nlp_missed, total_damaged)
    ci_g_fa = clopper_pearson_ci(genai_fa, total_resellable)
    ci_n_fa = clopper_pearson_ci(nlp_fa, total_resellable)

    print("\n=== 3. Missed-Damage Errors & Exact Clopper-Pearson 95% CIs (Tables 4.6 & 4.9) ===")
    print(
        f"GenAI missed damage:      {genai_missed:>2} / {total_damaged} "
        f"({genai_missed / total_damaged * 100:4.1f}%) "
        f"| exact 95% CI [{ci_g_miss[0] * 100:4.1f}%, {ci_g_miss[1] * 100:4.1f}%]"
    )
    print(
        f"Legacy NLP missed damage: {nlp_missed:>2} / {total_damaged} "
        f"({nlp_missed / total_damaged * 100:4.1f}%) "
        f"| exact 95% CI [{ci_n_miss[0] * 100:4.1f}%, {ci_n_miss[1] * 100:4.1f}%]"
    )
    print(
        f"Fisher's exact test ({genai_missed}/{total_damaged} vs. "
        f"{nlp_missed}/{total_damaged}): p = {p_fisher:.2e}"
    )
    print(
        f"GenAI false alarms:       {genai_fa:>2} / {total_resellable} "
        f"({genai_fa / total_resellable * 100:4.1f}%) "
        f"| exact 95% CI [{ci_g_fa[0] * 100:4.1f}%, {ci_g_fa[1] * 100:4.1f}%]"
    )
    print(
        f"Legacy NLP false alarms:  {nlp_fa:>2} / {total_resellable} "
        f"({nlp_fa / total_resellable * 100:4.1f}%) "
        f"| exact 95% CI [{ci_n_fa[0] * 100:4.1f}%, {ci_n_fa[1] * 100:4.1f}%]"
    )

    sm_g = screening_metrics_from_matrix(genai_mat)
    sm_n = screening_metrics_from_matrix(nlp_mat)
    print("\n=== 4. HITL Inspection Screening Metrics (Table 4.10) ===")
    print(
        f"Sensitivity (damaged flagged):   GenAI = {sm_g['sensitivity'] * 100:5.1f}% | "
        f"NLP = {sm_n['sensitivity'] * 100:5.1f}%"
    )
    print(
        f"Specificity (resellable passed): GenAI = {sm_g['specificity'] * 100:5.1f}% | "
        f"NLP = {sm_n['specificity'] * 100:5.1f}%"
    )
    print(
        f"Damaged in predicted Resellable: GenAI = {sm_g['damaged_share_in_pred_resellable'] * 100:5.1f}% | "
        f"NLP = {sm_n['damaged_share_in_pred_resellable'] * 100:5.1f}%"
    )
    print(
        f"Share routed to human review:    GenAI = {sm_g['flagged_share'] * 100:5.1f}% | "
        f"NLP = {sm_n['flagged_share'] * 100:5.1f}%"
    )
    print(
        f"True damaged among flagged:      GenAI = {sm_g['ppv_damaged_among_flagged'] * 100:5.1f}% | "
        f"NLP = {sm_n['ppv_damaged_among_flagged'] * 100:5.1f}%"
    )

    print("\n=== 5. Weighted Error Cost Across Cost Ratios r (Table 4.11) ===")
    for row in compute_weighted_error_costs(
        genai_false_alarms=genai_fa,
        genai_missed_damages=genai_missed,
        nlp_false_alarms=nlp_fa,
        nlp_missed_damages=nlp_missed,
    ):
        print(
            f"r = {row['r']:>2}: GenAI = {row['genai_weighted_cost']:>3} | "
            f"NLP = {row['nlp_weighted_cost']:>3} -> lower: {row['lower_cost_method']}"
        )

    print("\n=== 6. PDV Avoidable Repeat-Return Cost Floor (Table 4.12, Optoro 26.5%) ===")
    for row in compute_pdv_sensitivity(
        nlp_missed_count=nlp_missed,
        genai_missed_count=genai_missed,
        total_damaged=total_damaged,
    ):
        print(
            f"Item ${row['item_value_usd']:>5.0f} (cycle ${row['cost_per_repeat_return_usd']:>5.2f}): "
            f"NLP sample ({nlp_missed} missed) = ${row['nlp_sample_cost_usd']:>6.2f} | "
            f"NLP per 100 damaged = ${row['nlp_per_100_damaged_usd']:>7.2f} | "
            f"GenAI = ${row['genai_sample_cost_usd']:.2f}"
        )

    co2_g = illustrative_unnecessary_disposal_co2(genai_false_severe, total_resellable)
    co2_n = illustrative_unnecessary_disposal_co2(nlp_false_severe, total_resellable)
    print(
        "\nIllustrative unnecessary-disposal rate (Resellable -> Severe): "
        f"GenAI = {co2_g['false_severe_rate'] * 100:.1f}% ({co2_g['per_100_resellable_co2_kg']:.0f} kg CO2/100) | "
        f"NLP = {co2_n['false_severe_rate'] * 100:.1f}% ({co2_n['per_100_resellable_co2_kg']:.0f} kg CO2/100)"
    )


def _print_appendix_b_section() -> None:
    print("\n=== 9. Appendix B Representative Reviews — Legacy NLP Baseline Behavior ===")
    with SAMPLE_CSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pred, term = classify_legacy_nlp(row["review_text"])
            match_note = f"matched '{term}'" if term else "no keyword match"
            print(
                f"{row['id']}: consensus={row['final_consensus']:<13} | "
                f"legacy_nlp={pred:<13} ({match_note})"
            )


def _print_department_and_satisfaction(
    dept_rows: List[Dict[str, Any]],
    sat_rows: List[Dict[str, Any]],
) -> None:
    print("\n=== 8. Department Breakdown & Satisfaction Summary (Tables 4.7 & 4.8) ===")
    for row in dept_rows:
        g_pct = (row["genai_agree"] / row["n"]) * 100.0
        n_pct = (row["nlp_agree"] / row["n"]) * 100.0
        print(
            f"{row['department']:<10} (n={row['n']:>3}): "
            f"GenAI {row['genai_agree']:>3}/{row['n']:<3} ({g_pct:5.1f}%) | "
            f"NLP {row['nlp_agree']:>3}/{row['n']:<3} ({n_pct:5.1f}%)"
        )
    for row in sat_rows:
        print(
            f"{row['disposition']:<14} (n={row['n']:>3}): "
            f"mean rating = {row['mean_star_rating']:.2f} | "
            f"recommended = {row['recommended_pct']:4.1f}%"
        )


def _recompute_from_annotations(annotations_path: Path, kaggle_csv: Optional[Path] = None) -> None:
    """Full row-level recomputation directly from annotations_340.csv."""
    with annotations_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    fieldnames = set(rows[0].keys() if rows else ())
    required = {"coder_1", "coder_2", "final_consensus", "genai_run1"}
    missing = required - fieldnames
    if missing:
        raise ValueError(f"{annotations_path.name} missing required columns: {sorted(missing)}")

    reviews: Optional[List[str]] = None
    if kaggle_csv is not None:
        if "kaggle_row_index" not in fieldnames:
            raise ValueError(f"{annotations_path.name} missing 'kaggle_row_index' needed for --kaggle-csv.")
        kaggle_map = _load_kaggle_reviews(kaggle_csv)
        reviews = []
        for r in rows:
            kidx = int(r["kaggle_row_index"])
            if kidx not in kaggle_map:
                raise ValueError(f"kaggle_row_index {kidx} not found in {kaggle_csv.name}.")
            reviews.append(kaggle_map[kidx])
    elif "review_text" in fieldnames:
        reviews = [r["review_text"] for r in rows]

    coder_1 = [r["coder_1"] for r in rows]
    coder_2 = [r["coder_2"] for r in rows]
    consensus = [r["final_consensus"] for r in rows]
    genai_r1 = [r["genai_run1"] for r in rows]

    if reviews is not None:
        nlp_a = classify_batch_legacy_nlp(reviews, variant="A_original")
        if "legacy_nlp" in fieldnames:
            stored_nlp = [r["legacy_nlp"] for r in rows]
            if nlp_a != stored_nlp:
                mismatches = sum(1 for a, b in zip(nlp_a, stored_nlp) if a != b)
                raise ValueError(
                    f"Legacy NLP mismatch between --kaggle-csv text and stored column: {mismatches} rows."
                )
    elif "legacy_nlp" in fieldnames:
        nlp_a = [r["legacy_nlp"] for r in rows]
    else:
        raise ValueError(
            f"{annotations_path.name} must contain 'legacy_nlp', 'review_text', or be paired with --kaggle-csv."
        )

    data = json.loads(TABLES_JSON.read_text(encoding="utf-8"))

    print(f"=== 1. Row-Level Reliability Summary from {annotations_path.name} (N = {len(rows)}) ===")
    for label, a, b in [
        ("Coder 1 vs. Coder 2 (indep.)", coder_1, coder_2),
        ("GenAI (Run 1) vs. Consensus", genai_r1, consensus),
        ("Legacy NLP vs. Consensus", nlp_a, consensus),
    ]:
        k, lo, hi = bootstrap_kappa_ci(a, b, n_boot=2000, seed=42)
        print(
            f"{label:<30}: raw = {_raw_agreement_pct(a, b):6.2f}% | "
            f"kappa = {k:.2f} (95% bootstrap CI [{lo:.2f}, {hi:.2f}])"
        )
    for label, a, b in [
        ("GenAI (Run 1) vs. Coder 1", genai_r1, coder_1),
        ("GenAI (Run 1) vs. Coder 2", genai_r1, coder_2),
    ]:
        print(
            f"{label:<30}: raw = {_raw_agreement_pct(a, b):6.2f}% | "
            f"kappa = {cohens_kappa(a, b):.2f}"
        )
    if "genai_run2" in fieldnames:
        genai_r2 = [r["genai_run2"] for r in rows]
        print(
            f"{'GenAI Run 1 vs. Run 2':<30}: raw = {_raw_agreement_pct(genai_r1, genai_r2):6.2f}% | "
            f"kappa = {cohens_kappa(genai_r1, genai_r2):.2f}"
        )

    genai_mat = _confusion_matrix(consensus, genai_r1)
    nlp_mat = _confusion_matrix(consensus, nlp_a)
    correct_g = [g == h for g, h in zip(genai_r1, consensus)]
    correct_n = [n == h for n, h in zip(nlp_a, consensus)]
    chi2, p_mc, b, c = mcnemar_test(correct_g, correct_n)
    _print_error_and_cost_sections(genai_mat, nlp_mat, chi2, p_mc, b, c)

    print("\n=== 7. Legacy NLP Keyword Sensitivity (Table 4.5) ===")
    if reviews is not None:
        for variant in KEYWORD_VARIANTS:
            preds = classify_batch_legacy_nlp(reviews, variant=variant)
            print(
                f"{variant:<24} | raw = {_raw_agreement_pct(preds, consensus):6.2f}% | "
                f"kappa = {cohens_kappa(preds, consensus):.2f}"
            )
    else:
        print("(Published results from verified_thesis_tables.json; pass --kaggle-csv to re-run from text)")
        for row in data["table_4_5_keyword_sensitivity"]:
            print(
                f"{row['variant']:<72} | raw = {row['raw_agreement_pct']:6.2f}% | "
                f"kappa = {row['cohens_kappa']:.2f}"
            )

    if {"department", "rating", "recommended_ind"} <= fieldnames:
        present_depts = [d for d in DEPT_ORDER if any(r["department"] == d for r in rows)]
        extra_depts = sorted({r["department"] for r in rows} - set(present_depts))
        dept_rows: List[Dict[str, Any]] = []
        for dept in present_depts + extra_depts:
            idxs = [i for i, r in enumerate(rows) if r["department"] == dept]
            dept_rows.append(
                {
                    "department": dept,
                    "n": len(idxs),
                    "genai_agree": sum(1 for i in idxs if genai_r1[i] == consensus[i]),
                    "nlp_agree": sum(1 for i in idxs if nlp_a[i] == consensus[i]),
                }
            )
        sat_rows: List[Dict[str, Any]] = []
        for disp in LABELS:
            idxs = [i for i, h in enumerate(consensus) if h == disp]
            sat_rows.append(
                {
                    "disposition": disp,
                    "n": len(idxs),
                    "mean_star_rating": round(sum(int(rows[i]["rating"]) for i in idxs) / len(idxs), 2),
                    "recommended_pct": round(
                        sum(int(rows[i]["recommended_ind"]) for i in idxs) / len(idxs) * 100.0, 1
                    ),
                }
            )
        _print_department_and_satisfaction(dept_rows, sat_rows)
    else:
        _print_department_and_satisfaction(
            data["table_4_7_department_breakdown"],
            data["table_4_8_customer_satisfaction"],
        )

    _print_appendix_b_section()


def _verify_from_published_tables() -> None:
    """Verify every Chapter 4 statistic from verified_thesis_tables.json."""
    data = json.loads(TABLES_JSON.read_text(encoding="utf-8"))

    genai_mat = data["table_4_2_genai_confusion_matrix"]["matrix"]
    nlp_mat = data["table_4_4_nlp_confusion_matrix"]["matrix"]

    y_true_g, y_pred_g = expand_confusion_matrix(genai_mat)
    y_true_n, y_pred_n = expand_confusion_matrix(nlp_mat)

    kappa_g, lo_g, hi_g = bootstrap_kappa_ci(y_true_g, y_pred_g, n_boot=2000, seed=42)
    kappa_n, lo_n, hi_n = bootstrap_kappa_ci(y_true_n, y_pred_n, n_boot=2000, seed=42)

    agree_g = _raw_agreement_pct(y_true_g, y_pred_g)
    agree_n = _raw_agreement_pct(y_true_n, y_pred_n)

    print("=== 1. Headline Reliability vs. Human Consensus (Tables 4.1 - 4.4, N = 340) ===")
    print(
        f"GenAI (Run 1):       raw = {agree_g:6.2f}% | "
        f"kappa = {kappa_g:.2f} (95% bootstrap CI [{lo_g:.2f}, {hi_g:.2f}])"
    )
    print(
        f"Legacy NLP baseline: raw = {agree_n:6.2f}% | "
        f"kappa = {kappa_n:.2f} (95% bootstrap CI [{lo_n:.2f}, {hi_n:.2f}])"
    )

    mc = data["section_4_3_mcnemar_paired_counts"]
    chi2, p_mc, b, c = mcnemar_from_counts(mc["genai_correct_nlp_wrong"], mc["nlp_correct_genai_wrong"])
    _print_error_and_cost_sections(genai_mat, nlp_mat, chi2, p_mc, b, c)

    print("\n=== 7. Legacy NLP Keyword Sensitivity (Table 4.5) ===")
    for row in data["table_4_5_keyword_sensitivity"]:
        print(
            f"{row['variant']:<72} | raw = {row['raw_agreement_pct']:6.2f}% | "
            f"kappa = {row['cohens_kappa']:.2f}"
        )

    _print_department_and_satisfaction(
        data["table_4_7_department_breakdown"],
        data["table_4_8_customer_satisfaction"],
    )
    _print_appendix_b_section()


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Chapter 4 empirical tables of Karimi (2026).")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATIONS_CSV,
        help="Path to row-level 340-review annotation CSV.",
    )
    parser.add_argument(
        "--kaggle-csv",
        type=Path,
        default=None,
        help="Optional local path to Kaggle 'Womens Clothing E-Commerce Reviews.csv' to join review text.",
    )
    args = parser.parse_args()

    if args.annotations.is_file():
        _recompute_from_annotations(args.annotations, kaggle_csv=args.kaggle_csv)
    else:
        _verify_from_published_tables()


if __name__ == "__main__":
    main()
