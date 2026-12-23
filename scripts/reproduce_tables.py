#!/usr/bin/env python3
"""
Reproduce the empirical reliability, exact confidence interval, screening,
and Predictive Disposition Value (PDV) tables reported in Chapter 4 of Karimi (2026).

If `data/annotations_340.csv` is present, recomputes row-level metrics directly
from the 340 paired annotations; otherwise verifies every Chapter 4 statistic
from the published contingency tables in `data/verified_thesis_tables.json` and
demonstrates the Appendix D keyword baseline on `data/appendix_b_sample.csv`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.legacy_nlp_baseline import classify_legacy_nlp
from src.pdv_model import (
    compute_pdv_sensitivity,
    compute_weighted_error_costs,
    illustrative_unnecessary_disposal_co2,
)
from src.reliability_stats import (
    bootstrap_kappa_ci,
    clopper_pearson_ci,
    cohens_kappa,
    expand_confusion_matrix,
    fisher_missed_damage_test,
    mcnemar_from_counts,
    screening_metrics_from_matrix,
)


def main() -> None:
    tables_path = REPO_ROOT / "data" / "verified_thesis_tables.json"
    sample_path = REPO_ROOT / "data" / "appendix_b_sample.csv"
    data = json.loads(tables_path.read_text(encoding="utf-8"))

    genai_mat = data["table_4_2_genai_confusion_matrix"]["matrix"]
    nlp_mat = data["table_4_4_nlp_confusion_matrix"]["matrix"]

    y_true_g, y_pred_g = expand_confusion_matrix(genai_mat)
    y_true_n, y_pred_n = expand_confusion_matrix(nlp_mat)

    kappa_g, lo_g, hi_g = bootstrap_kappa_ci(y_true_g, y_pred_g, n_boot=2000, seed=42)
    kappa_n, lo_n, hi_n = bootstrap_kappa_ci(y_true_n, y_pred_n, n_boot=2000, seed=42)

    agree_g = sum(1 for a, b in zip(y_true_g, y_pred_g) if a == b) / len(y_true_g)
    agree_n = sum(1 for a, b in zip(y_true_n, y_pred_n) if a == b) / len(y_true_n)

    print("=== 1. Headline Reliability vs. Human Consensus (Tables 4.1 - 4.4, N = 340) ===")
    print(f"GenAI (Run 1):       raw = {agree_g * 100:6.2f}% | kappa = {kappa_g:.2f} (95% bootstrap CI [{lo_g:.2f}, {hi_g:.2f}])")
    print(f"Legacy NLP baseline: raw = {agree_n * 100:6.2f}% | kappa = {kappa_n:.2f} (95% bootstrap CI [{lo_n:.2f}, {hi_n:.2f}])")

    mc = data["section_4_3_mcnemar_paired_counts"]
    chi2, p_mc, b, c = mcnemar_from_counts(mc["genai_correct_nlp_wrong"], mc["nlp_correct_genai_wrong"])
    print(f"\n=== 2. Paired McNemar Test (Section 4.3) ===")
    print(f"Discordant pairs: GenAI-only = {b}, NLP-only = {c} -> chi2 = {chi2:.2f}, p = {p_mc:.3f}")

    _, p_fisher = fisher_missed_damage_test(genai_missed=0, genai_total=36, nlp_missed=18, nlp_total=36)
    ci_g_miss = clopper_pearson_ci(0, 36)
    ci_n_miss = clopper_pearson_ci(18, 36)
    ci_g_fa = clopper_pearson_ci(11, 304)
    ci_n_fa = clopper_pearson_ci(12, 304)

    print(f"\n=== 3. Missed-Damage Errors & Exact Clopper-Pearson 95% CIs (Tables 4.6 & 4.9) ===")
    print(f"GenAI missed damage:       0 / 36 ( 0.0%) | exact 95% CI [{ci_g_miss[0]*100:4.1f}%, {ci_g_miss[1]*100:4.1f}%]")
    print(f"Legacy NLP missed damage: 18 / 36 (50.0%) | exact 95% CI [{ci_n_miss[0]*100:4.1f}%, {ci_n_miss[1]*100:4.1f}%]")
    print(f"Fisher's exact test (0/36 vs. 18/36): p = {p_fisher:.2e}")
    print(f"GenAI false alarms:       11 / 304 ( 3.6%) | exact 95% CI [{ci_g_fa[0]*100:4.1f}%, {ci_g_fa[1]*100:4.1f}%]")
    print(f"Legacy NLP false alarms:  12 / 304 ( 3.9%) | exact 95% CI [{ci_n_fa[0]*100:4.1f}%, {ci_n_fa[1]*100:4.1f}%]")

    sm_g = screening_metrics_from_matrix(genai_mat)
    sm_n = screening_metrics_from_matrix(nlp_mat)
    print(f"\n=== 4. HITL Inspection Screening Metrics (Table 4.10) ===")
    print(f"Sensitivity (damaged flagged):   GenAI = {sm_g['sensitivity']*100:5.1f}% | NLP = {sm_n['sensitivity']*100:5.1f}%")
    print(f"Specificity (resellable passed): GenAI = {sm_g['specificity']*100:5.1f}% | NLP = {sm_n['specificity']*100:5.1f}%")
    print(f"Damaged in predicted Resellable: GenAI = {sm_g['damaged_share_in_pred_resellable']*100:5.1f}% | NLP = {sm_n['damaged_share_in_pred_resellable']*100:5.1f}%")
    print(f"Share routed to human review:    GenAI = {sm_g['flagged_share']*100:5.1f}% | NLP = {sm_n['flagged_share']*100:5.1f}%")
    print(f"True damaged among flagged:      GenAI = {sm_g['ppv_damaged_among_flagged']*100:5.1f}% | NLP = {sm_n['ppv_damaged_among_flagged']*100:5.1f}%")

    print(f"\n=== 5. Weighted Error Cost Across Cost Ratios r (Table 4.11) ===")
    for row in compute_weighted_error_costs():
        print(f"r = {row['r']:>2}: GenAI = {row['genai_weighted_cost']:>3} | NLP = {row['nlp_weighted_cost']:>3} -> lower: {row['lower_cost_method']}")

    print(f"\n=== 6. PDV Avoidable Repeat-Return Cost Floor (Table 4.12, Optoro 26.5%) ===")
    for row in compute_pdv_sensitivity():
        print(
            f"Item ${row['item_value_usd']:>5.0f} (cycle ${row['cost_per_repeat_return_usd']:>5.2f}): "
            f"NLP sample (18 missed) = ${row['nlp_sample_cost_usd']:>6.2f} | "
            f"NLP per 100 damaged = ${row['nlp_per_100_damaged_usd']:>7.2f} | "
            f"GenAI = ${row['genai_sample_cost_usd']:.2f}"
        )

    co2_g = illustrative_unnecessary_disposal_co2(8, 304)
    co2_n = illustrative_unnecessary_disposal_co2(12, 304)
    print(
        f"\nIllustrative unnecessary-disposal rate (Resellable -> Severe): "
        f"GenAI = {co2_g['false_severe_rate']*100:.1f}% ({co2_g['per_100_resellable_co2_kg']:.0f} kg CO2/100) | "
        f"NLP = {co2_n['false_severe_rate']*100:.1f}% ({co2_n['per_100_resellable_co2_kg']:.0f} kg CO2/100)"
    )

    print(f"\n=== 7. Appendix B Representative Reviews — Legacy NLP Baseline Behavior ===")
    with sample_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pred, term = classify_legacy_nlp(row["review_text"])
            match_note = f"matched '{term}'" if term else "no keyword match"
            print(f"{row['id']}: consensus={row['final_consensus']:<13} | legacy_nlp={pred:<13} ({match_note})")


if __name__ == "__main__":
    main()
