"""Automated verification tests for every empirical result reported in Karimi (2026)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from src.genai_classifier import load_system_prompt, parse_classifier_json
from src.legacy_nlp_baseline import classify_legacy_nlp
from src.pdv_model import (
    compute_pdv_sensitivity,
    compute_weighted_error_costs,
    repeat_return_cost_floor,
)
from src.reliability_stats import (
    bootstrap_kappa_ci,
    bootstrap_pdv_cost_gap,
    clopper_pearson_ci,
    cohens_kappa,
    expand_confusion_matrix,
    fisher_missed_damage_test,
    mcnemar_from_counts,
    screening_metrics_from_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_JSON = REPO_ROOT / "data" / "verified_thesis_tables.json"


class TestThesisReplication(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tables = json.loads(TABLES_JSON.read_text(encoding="utf-8"))
        cls.genai_matrix = cls.tables["table_4_2_genai_confusion_matrix"]["matrix"]
        cls.nlp_matrix = cls.tables["table_4_4_nlp_confusion_matrix"]["matrix"]

    def test_confusion_matrix_totals_and_kappa(self) -> None:
        y_true_g, y_pred_g = expand_confusion_matrix(self.genai_matrix)
        y_true_n, y_pred_n = expand_confusion_matrix(self.nlp_matrix)

        self.assertEqual(len(y_true_g), 340)
        self.assertEqual(len(y_true_n), 340)

        agree_g = sum(1 for a, b in zip(y_true_g, y_pred_g) if a == b) / 340
        agree_n = sum(1 for a, b in zip(y_true_n, y_pred_n) if a == b) / 340
        self.assertAlmostEqual(agree_g * 100, 95.29, places=2)
        self.assertAlmostEqual(agree_n * 100, 90.59, places=2)

        self.assertAlmostEqual(round(cohens_kappa(y_true_g, y_pred_g), 2), 0.79)
        self.assertAlmostEqual(round(cohens_kappa(y_true_n, y_pred_n), 2), 0.48)

        point_g, lo_g, hi_g = bootstrap_kappa_ci(y_true_g, y_pred_g, n_boot=2000, seed=42)
        self.assertAlmostEqual(round(point_g, 2), 0.79)
        self.assertGreater(lo_g, 0.65)
        self.assertLess(hi_g, 0.90)

    def test_mcnemar_paired_significance(self) -> None:
        mc = self.tables["section_4_3_mcnemar_paired_counts"]
        self.assertEqual(
            mc["both_correct"] + mc["genai_correct_nlp_wrong"] + mc["nlp_correct_genai_wrong"] + mc["both_wrong"],
            340,
        )
        chi2, p_val, b, c = mcnemar_from_counts(mc["genai_correct_nlp_wrong"], mc["nlp_correct_genai_wrong"])
        self.assertEqual((b, c), (28, 12))
        self.assertEqual(chi2, 5.625)
        self.assertAlmostEqual(round(p_val, 3), 0.018)

    def test_fisher_exact_and_clopper_pearson_intervals(self) -> None:
        _, p_fisher = fisher_missed_damage_test(0, 36, 18, 36)
        self.assertAlmostEqual(p_fisher, 4.38e-7, delta=1e-8)

        lo_g, hi_g = clopper_pearson_ci(0, 36)
        lo_n, hi_n = clopper_pearson_ci(18, 36)
        self.assertEqual(lo_g, 0.0)
        self.assertAlmostEqual(round(hi_g * 100, 1), 9.7)
        self.assertAlmostEqual(round(lo_n * 100, 1), 32.9)
        self.assertAlmostEqual(round(hi_n * 100, 1), 67.1)

        fa_lo_g, fa_hi_g = clopper_pearson_ci(11, 304)
        fa_lo_n, fa_hi_n = clopper_pearson_ci(12, 304)
        self.assertAlmostEqual(round(fa_lo_g * 100, 1), 1.8)
        self.assertAlmostEqual(round(fa_hi_g * 100, 1), 6.4)
        self.assertAlmostEqual(round(fa_lo_n * 100, 1), 2.1)
        self.assertAlmostEqual(round(fa_hi_n * 100, 1), 6.8)

    def test_screening_metrics_table_4_10(self) -> None:
        sm_g = screening_metrics_from_matrix(self.genai_matrix)
        sm_n = screening_metrics_from_matrix(self.nlp_matrix)

        self.assertAlmostEqual(sm_g["sensitivity"] * 100, 100.0, places=1)
        self.assertAlmostEqual(sm_n["sensitivity"] * 100, 50.0, places=1)
        self.assertAlmostEqual(round(sm_g["specificity"] * 100, 1), 96.4)
        self.assertAlmostEqual(round(sm_n["specificity"] * 100, 1), 96.1)
        self.assertAlmostEqual(round(sm_g["flagged_share"] * 100, 1), 13.8)
        self.assertAlmostEqual(round(sm_n["flagged_share"] * 100, 1), 8.8)
        self.assertAlmostEqual(round(sm_g["ppv_damaged_among_flagged"] * 100, 1), 76.6)
        self.assertAlmostEqual(round(sm_n["ppv_damaged_among_flagged"] * 100, 1), 60.0)

    def test_pdv_cost_floor_and_bootstrap(self) -> None:
        self.assertEqual(repeat_return_cost_floor(50.0, 0.265), 13.25)
        schedule = {row["item_value_usd"]: row for row in compute_pdv_sensitivity()}
        self.assertEqual(schedule[50.0]["nlp_sample_cost_usd"], 238.50)
        self.assertEqual(schedule[50.0]["nlp_per_100_damaged_usd"], 662.50)
        self.assertEqual(schedule[50.0]["genai_sample_cost_usd"], 0.0)

        for row in compute_weighted_error_costs():
            self.assertEqual(row["lower_cost_method"], "GenAI")

        # Reconstruct 340 review-level missed-damage outcomes (0 missed for GenAI, 18 missed for NLP)
        ids = list(range(340))
        human = {i: ("Severe Damage" if i < 36 else "Resellable") for i in ids}
        genai = {i: ("Severe Damage" if i < 36 else "Resellable") for i in ids}
        nlp = {i: ("Resellable" if i < 18 else ("Severe Damage" if i < 36 else "Resellable")) for i in ids}
        mean_gap, lo_gap, hi_gap = bootstrap_pdv_cost_gap(ids, human, genai, nlp, floor_cost=13.25, n_boot=2000, seed=42)
        self.assertAlmostEqual(mean_gap, 238.50, delta=5.0)
        self.assertGreater(lo_gap, 120.0)
        self.assertLess(hi_gap, 360.0)

    def test_legacy_nlp_word_boundary_and_failure_modes(self) -> None:
        # Word-boundary protection: "keyhole" does NOT trigger "hole", whereas "key hole" DOES (Section 4.3)
        self.assertEqual(classify_legacy_nlp("the back 'keyhole' is massive")[0], "Resellable")
        self.assertEqual(classify_legacy_nlp("an exaggerated key hole at the neckline")[0], "Severe Damage")
        # Decorative knit pattern false positive (R005)
        self.assertEqual(classify_legacy_nlp("lovely sweater with pointelle 'holes'")[0], "Severe Damage")
        # Tense and modality blindness (R012, R071)
        self.assertEqual(classify_legacy_nlp("I ruined the first pair last year")[0], "Severe Damage")
        self.assertEqual(classify_legacy_nlp("I feel like they will rip the moment I wear them")[0], "Severe Damage")
        # Genuine damage without keyword match (R007 / R064 missed-damage failure mode)
        self.assertEqual(
            classify_legacy_nlp("first time I washed them they came out with light spots all down the leg")[0],
            "Resellable",
        )

    def test_prompt_and_json_parser(self) -> None:
        prompt = load_system_prompt()
        self.assertIn("Resellable", prompt)
        self.assertIn("Minor Damage", prompt)
        self.assertIn("Severe Damage", prompt)
        parsed = parse_classifier_json('{"category": "Minor Damage", "justification": "Single snag on front bodice."}')
        self.assertEqual(parsed["category"], "Minor Damage")


if __name__ == "__main__":
    unittest.main()
