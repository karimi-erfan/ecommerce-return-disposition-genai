"""Automated verification tests for every empirical result reported in Karimi (2026)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path

from src.genai_classifier import _build_request_payload, load_system_prompt, parse_classifier_json
from src.legacy_nlp_baseline import KEYWORD_VARIANTS, classify_legacy_nlp
from src.pdv_model import (
    compute_pdv_sensitivity,
    compute_weighted_error_costs,
    repeat_return_cost_floor,
    round_half_up,
)
from src.reliability_stats import (
    bootstrap_kappa_ci,
    bootstrap_pdv_cost_gap,
    clopper_pearson_ci,
    cohens_kappa,
    exact_paired_binomial_test,
    expand_confusion_matrix,
    fisher_missed_damage_test,
    mcnemar_from_counts,
    screening_metrics_from_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_JSON = REPO_ROOT / "data" / "verified_thesis_tables.json"
GEN_FIGURES_SCRIPT = REPO_ROOT / "scripts" / "generate_figures.py"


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

    def test_mcnemar_and_exact_paired_binomial(self) -> None:
        mc = self.tables["section_4_3_mcnemar_paired_counts"]
        self.assertEqual(
            mc["both_correct"]
            + mc["genai_correct_nlp_wrong"]
            + mc["nlp_correct_genai_wrong"]
            + mc["both_wrong"],
            340,
        )
        chi2, p_val, b, c = mcnemar_from_counts(
            mc["genai_correct_nlp_wrong"], mc["nlp_correct_genai_wrong"]
        )
        self.assertEqual((b, c), (28, 12))
        self.assertEqual(round_half_up(chi2, 2), 5.63)
        self.assertAlmostEqual(round(p_val, 3), 0.018)

        # Tie edge case: b == c must yield chi2 = 0.0, p = 1.0
        self.assertEqual(mcnemar_from_counts(5, 5), (0.0, 1.0, 5, 5))

        # Section 3.6 exact paired binomial check on the 36 damaged reviews (18 vs 0)
        p_binom = exact_paired_binomial_test(18, 0)
        self.assertAlmostEqual(p_binom, 7.63e-06, delta=1e-7)
        self.assertEqual(exact_paired_binomial_test(0, 0), 1.0)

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

    def test_screening_metrics_and_validation(self) -> None:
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

        with self.assertRaises(ValueError):
            screening_metrics_from_matrix([[1, 0], [0, 1]])
        with self.assertRaises(ValueError):
            screening_metrics_from_matrix([[0, 0, 0], [0, 1, 0], [0, 0, 1]])
        with self.assertRaises(ValueError):
            expand_confusion_matrix([[1, -1, 0], [0, 0, 0], [0, 0, 0]])

    def test_pdv_rounding_cost_floor_and_bootstrap(self) -> None:
        self.assertEqual(round_half_up(6.625, 2), 6.63)
        self.assertEqual(round_half_up(5.625, 2), 5.63)
        self.assertEqual(repeat_return_cost_floor(25.0, 0.265), 6.63)
        self.assertEqual(repeat_return_cost_floor(50.0, 0.265), 13.25)
        self.assertEqual(repeat_return_cost_floor(75.0, 0.265), 19.88)

        schedule = {row["item_value_usd"]: row for row in compute_pdv_sensitivity()}
        self.assertEqual(schedule[25.0]["cost_per_repeat_return_usd"], 6.63)
        self.assertEqual(schedule[50.0]["nlp_sample_cost_usd"], 238.50)
        self.assertEqual(schedule[50.0]["nlp_per_100_damaged_usd"], 662.50)
        self.assertEqual(schedule[50.0]["genai_sample_cost_usd"], 0.0)
        self.assertEqual(schedule[100.0]["nlp_per_100_damaged_usd"], 1325.00)

        for row in compute_weighted_error_costs():
            self.assertEqual(row["lower_cost_method"], "GenAI")

        ids = list(range(340))
        human = {i: ("Severe Damage" if i < 36 else "Resellable") for i in ids}
        genai = {i: ("Severe Damage" if i < 36 else "Resellable") for i in ids}
        nlp = {
            i: ("Resellable" if i < 18 else ("Severe Damage" if i < 36 else "Resellable"))
            for i in ids
        }
        mean_gap, lo_gap, hi_gap = bootstrap_pdv_cost_gap(
            ids, human, genai, nlp, floor_cost=13.25, n_boot=2000, seed=42
        )
        mean_gap_repeat, lo_gap_repeat, hi_gap_repeat = bootstrap_pdv_cost_gap(
            ids, human, genai, nlp, floor_cost=13.25, n_boot=2000, seed=42
        )
        self.assertAlmostEqual(mean_gap, 238.50, delta=5.0)
        self.assertGreater(lo_gap, 120.0)
        self.assertLess(hi_gap, 360.0)
        self.assertEqual((mean_gap, lo_gap, hi_gap), (mean_gap_repeat, lo_gap_repeat, hi_gap_repeat))

    def test_legacy_nlp_variants_and_failure_modes(self) -> None:
        self.assertEqual(
            set(KEYWORD_VARIANTS.keys()),
            {"A_original", "B_remove_tense_blind", "C_add_extra_terms", "D_remove_hole", "E_minimal"},
        )
        # Word-boundary protection: "keyhole" != "hole", whereas "key hole" triggers "hole"
        self.assertEqual(classify_legacy_nlp("the back 'keyhole' is massive")[0], "Resellable")
        self.assertEqual(
            classify_legacy_nlp("an exaggerated key hole at the neckline")[0], "Severe Damage"
        )
        # Variant D drops "hole"/"holes"; Variant B drops "ruined"
        self.assertEqual(
            classify_legacy_nlp("small hole on sleeve", variant="D_remove_hole")[0], "Resellable"
        )
        self.assertEqual(
            classify_legacy_nlp("fabric ruined after wash", variant="B_remove_tense_blind")[0],
            "Resellable",
        )
        # Variant C adds "stained" (Minor) and "defective" (Severe)
        self.assertEqual(
            classify_legacy_nlp("arrived slightly stained", variant="C_add_extra_terms")[0],
            "Minor Damage",
        )
        self.assertEqual(
            classify_legacy_nlp("zipper is defective", variant="C_add_extra_terms")[0],
            "Severe Damage",
        )
        # Decorative knit pattern false positive (R005) & tense/modality blindness (R012, R071)
        self.assertEqual(classify_legacy_nlp("lovely sweater with pointelle 'holes'")[0], "Severe Damage")
        self.assertEqual(classify_legacy_nlp("I ruined the first pair last year")[0], "Severe Damage")
        self.assertEqual(
            classify_legacy_nlp("I feel like they will rip the moment I wear them")[0],
            "Severe Damage",
        )
        # Genuine damage without keyword match (R064)
        self.assertEqual(
            classify_legacy_nlp("first time I washed them they came out with light spots all down the leg")[0],
            "Resellable",
        )

    def test_prompt_and_json_parser(self) -> None:
        prompt = load_system_prompt()
        self.assertIn("Resellable", prompt)
        self.assertIn("Minor Damage", prompt)
        self.assertIn("Severe Damage", prompt)
        parsed = parse_classifier_json(
            '```json\n{"category": "Minor Damage", "justification": "Single snag on front bodice."}\n```'
        )
        self.assertEqual(parsed["category"], "Minor Damage")
        with self.assertRaises(ValueError):
            parse_classifier_json('{"category": "Unknown", "justification": "Invalid label."}')
        with self.assertRaises(ValueError):
            parse_classifier_json('{"category": "Resellable", "justification": "   "}')

        # OpenRouter vs. OpenAI reasoning parameter compatibility
        or_payload = _build_request_payload(
            review_text="Small snag on sleeve.",
            model="openai/gpt-6-luna",
            system_prompt=prompt,
            base_url="https://openrouter.ai/api/v1/chat/completions",
            reasoning_effort="high",
        )
        self.assertEqual(or_payload["reasoning"], {"effort": "high"})
        self.assertNotIn("reasoning_effort", or_payload)

        oa_payload = _build_request_payload(
            review_text="Small snag on sleeve.",
            model="gpt-6-luna",
            system_prompt=prompt,
            base_url="https://api.openai.com/v1/chat/completions",
            reasoning_effort="high",
        )
        self.assertEqual(oa_payload["reasoning_effort"], "high")
        self.assertNotIn("reasoning", oa_payload)

    def test_svg_figures_match_generator(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(GEN_FIGURES_SCRIPT), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_colab_notebook_executes_cleanly(self) -> None:
        import io
        import os
        from contextlib import redirect_stdout

        nb_path = REPO_ROOT / "notebooks" / "01_thesis_replication_walkthrough.ipynb"
        self.assertTrue(nb_path.is_file(), "Colab notebook missing")
        raw_text = nb_path.read_text(encoding="utf-8")
        self.assertNotIn("/home/", raw_text, "Local filesystem path leaked into notebook")
        nb = json.loads(raw_text)
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 6)
        has_embedded_svg = any(
            "image/svg+xml" in out.get("data", {})
            for cell in code_cells
            for out in cell.get("outputs", [])
        )
        self.assertTrue(has_embedded_svg, "Notebook missing embedded image/svg+xml outputs")

        old_cwd = Path.cwd()
        os.chdir(REPO_ROOT)
        ns: dict[str, object] = {}
        try:
            for cell in code_cells:
                src = "".join(cell["source"])
                with redirect_stdout(io.StringIO()):
                    exec(compile(src, f"<notebook:{cell.get('id', 'cell')}>", "exec"), ns)
        finally:
            os.chdir(old_cwd)

    def test_annotations_340_row_level_replication(self) -> None:
        annotations_path = REPO_ROOT / "data" / "annotations_340.csv"
        self.assertTrue(annotations_path.is_file(), "data/annotations_340.csv missing")

        with annotations_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
            fieldnames = list(rows[0].keys()) if rows else []

        self.assertEqual(len(rows), 340)
        self.assertNotIn("review_text", fieldnames)
        self.assertEqual([r["review_id"] for r in rows], [f"R{i:03d}" for i in range(1, 341)])
        self.assertEqual(len({int(r["kaggle_row_index"]) for r in rows}), 340)

        labels = ("Resellable", "Minor Damage", "Severe Damage")
        label_cols = ("coder_1", "coder_2", "final_consensus", "genai_run1", "genai_run2", "legacy_nlp")
        for col in label_cols:
            self.assertTrue(all(r[col] in labels for r in rows), f"Invalid label in {col}")

        c1 = [r["coder_1"] for r in rows]
        c2 = [r["coder_2"] for r in rows]
        cons = [r["final_consensus"] for r in rows]
        g1 = [r["genai_run1"] for r in rows]
        g2 = [r["genai_run2"] for r in rows]
        nlp = [r["legacy_nlp"] for r in rows]

        def raw_pct(a: list[str], b: list[str]) -> float:
            return round(sum(1 for x, y in zip(a, b) if x == y) / len(a) * 100.0, 2)

        pairs = [
            (c1, c2),
            (cons, g1),
            (c1, g1),
            (c2, g1),
            (g1, g2),
            (cons, nlp),
        ]
        summary = self.tables["table_4_1_agreement_summary"]
        self.assertEqual(len(summary), len(pairs))
        for expected, (a, b) in zip(summary, pairs):
            self.assertEqual(raw_pct(a, b), expected["raw_agreement_pct"], expected["comparison"])
            self.assertEqual(round(cohens_kappa(a, b), 2), expected["cohens_kappa"], expected["comparison"])

        def conf_mat(y_true: list[str], y_pred: list[str]) -> list[list[int]]:
            idx = {lbl: i for i, lbl in enumerate(labels)}
            mat = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
            for t, p in zip(y_true, y_pred):
                mat[idx[t]][idx[p]] += 1
            return mat

        self.assertEqual(conf_mat(cons, g1), self.genai_matrix)
        self.assertEqual(conf_mat(cons, nlp), self.nlp_matrix)

        mc = self.tables["section_4_3_mcnemar_paired_counts"]
        cg = [g == h for g, h in zip(g1, cons)]
        cn = [n == h for n, h in zip(nlp, cons)]
        self.assertEqual(sum(1 for x, y in zip(cg, cn) if x and y), mc["both_correct"])
        self.assertEqual(sum(1 for x, y in zip(cg, cn) if x and not y), mc["genai_correct_nlp_wrong"])
        self.assertEqual(sum(1 for x, y in zip(cg, cn) if not x and y), mc["nlp_correct_genai_wrong"])
        self.assertEqual(sum(1 for x, y in zip(cg, cn) if not x and not y), mc["both_wrong"])

        for expected in self.tables["table_4_7_department_breakdown"]:
            sub = [r for r in rows if r["department"] == expected["department"]]
            self.assertEqual(len(sub), expected["n"])
            self.assertEqual(sum(1 for r in sub if r["final_consensus"] == "Resellable"), expected["resellable"])
            self.assertEqual(sum(1 for r in sub if r["final_consensus"] == "Minor Damage"), expected["minor"])
            self.assertEqual(sum(1 for r in sub if r["final_consensus"] == "Severe Damage"), expected["severe"])
            self.assertEqual(sum(1 for r in sub if r["genai_run1"] == r["final_consensus"]), expected["genai_agree"])
            self.assertEqual(sum(1 for r in sub if r["legacy_nlp"] == r["final_consensus"]), expected["nlp_agree"])

        for expected in self.tables["table_4_8_customer_satisfaction"]:
            sub = [r for r in rows if r["final_consensus"] == expected["disposition"]]
            self.assertEqual(len(sub), expected["n"])
            mean_rating = round(sum(int(r["rating"]) for r in sub) / len(sub), 2)
            rec_pct = round(sum(int(r["recommended_ind"]) for r in sub) / len(sub) * 100.0, 1)
            self.assertEqual(mean_rating, expected["mean_star_rating"])
            self.assertEqual(rec_pct, expected["recommended_pct"])

        by_id = {r["review_id"]: r for r in rows}
        with (REPO_ROOT / "data" / "appendix_b_sample.csv").open("r", encoding="utf-8") as fh:
            for brow in csv.DictReader(fh):
                arow = by_id[brow["id"]]
                self.assertEqual(arow["coder_1"], brow["coder_1"])
                self.assertEqual(arow["coder_2"], brow["coder_2"])
                self.assertEqual(arow["final_consensus"], brow["final_consensus"])

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "reproduce_tables.py")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_zenodo_metadata_valid(self) -> None:
        zenodo_path = REPO_ROOT / ".zenodo.json"
        self.assertTrue(zenodo_path.is_file(), ".zenodo.json missing")
        data = json.loads(zenodo_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("upload_type"), "software")
        self.assertEqual(data.get("license"), "mit")
        self.assertEqual(data["creators"][0]["orcid"], "0009-0009-6802-087X")


if __name__ == "__main__":
    unittest.main()
