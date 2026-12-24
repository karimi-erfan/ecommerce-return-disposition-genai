#!/usr/bin/env python3
"""
Generate deterministic, publication-grade SVG figures from verified thesis tables.

Produces two vector charts inside `figures/` with explicit white backgrounds so
they stay crisp in both GitHub Light Mode and Dark Mode:
  - figures/fig1_kappa_bootstrap_ci.svg  (Thesis Figure 4.1)
  - figures/fig2_error_asymmetry_pdv.svg (Tables 4.9 & 4.11)

Pass `--check` in CI to verify committed SVGs match the generator output byte-for-byte.
"""

from __future__ import annotations

import argparse
import json
import sys
from html import escape
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pdv_model import compute_weighted_error_costs
from src.reliability_stats import clopper_pearson_ci, fisher_missed_damage_test

TABLES_JSON = REPO_ROOT / "data" / "verified_thesis_tables.json"
FIGURES_DIR = REPO_ROOT / "figures"

FONT_FAMILY = "ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def _build_fig1_kappa_ci(data: dict) -> str:
    """Horizontal forest plot of Cohen's kappa with 95% bootstrap CIs (Figure 4.1)."""
    rows_lookup = {r["comparison"]: r for r in data["table_4_1_agreement_summary"]}
    items = [
        (
            "Zero-Shot GenAI (Run 1)",
            "vs. Human Consensus",
            rows_lookup["GenAI (Run 1) vs. Human consensus"],
            "#0f766e",
        ),
        (
            "Human Inter-Coder",
            "Coder 1 vs. Coder 2 (blind)",
            rows_lookup["Coder 1 vs. Coder 2 (independent)"],
            "#1d4ed8",
        ),
        (
            "Legacy Keyword NLP",
            "vs. Human Consensus",
            rows_lookup["Legacy NLP baseline vs. Human consensus"],
            "#b91c1c",
        ),
    ]

    w, h = 860, 360
    plot_x0, plot_x1 = 235, 665
    plot_y0, plot_y1 = 94, 250
    x_min, x_max = 0.20, 1.00

    def x_pos(val: float) -> float:
        return plot_x0 + ((val - x_min) / (x_max - x_min)) * (plot_x1 - plot_x0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="Cohen kappa with 95 percent bootstrap confidence intervals">',
        "<defs>",
        '  <style type="text/css">',
        f"    text {{ font-family: {FONT_FAMILY}; }}",
        "    .title { font-size: 16px; font-weight: 700; fill: #0f172a; }",
        "    .subtitle { font-size: 12px; fill: #475569; }",
        "    .label { font-size: 13px; font-weight: 600; fill: #0f172a; }",
        "    .sublabel { font-size: 11px; fill: #64748b; }",
        "    .tick { font-size: 11px; fill: #475569; }",
        "    .band-label { font-size: 10.5px; font-weight: 600; fill: #64748b; }",
        "    .stat { font-size: 12px; font-weight: 700; fill: #0f172a; }",
        "    .footnote { font-size: 10.5px; fill: #64748b; }",
        "  </style>",
        "</defs>",
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>',
        '<text x="28" y="34" class="title">Figure 1. Inter-Rater and Classifier Reliability (Cohen\'s κ, 95% Bootstrap CI)</text>',
        '<text x="28" y="54" class="subtitle">Main blind-coded evaluation sample (N = 340 reviews; 2,000 percentile bootstrap resamples, seed = 42)</text>',
    ]

    # Landis & Koch shaded bands
    bands = [
        (0.20, 0.40, "#f8fafc", "Fair"),
        (0.40, 0.60, "#fefce8", "Moderate"),
        (0.60, 0.80, "#f0fdf4", "Substantial"),
        (0.80, 1.00, "#ecfeff", "Almost Perfect"),
    ]
    for b_lo, b_hi, fill, name in bands:
        bx = x_pos(b_lo)
        bw = x_pos(b_hi) - bx
        parts.append(f'<rect x="{bx:.1f}" y="{plot_y0}" width="{bw:.1f}" height="{plot_y1 - plot_y0}" fill="{fill}"/>')
        parts.append(f'<text x="{(bx + bw / 2):.1f}" y="{plot_y0 - 10}" text-anchor="middle" class="band-label">{escape(name)}</text>')

    # Vertical grid ticks
    for tick in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        tx = x_pos(tick)
        stroke = "#94a3b8" if tick in (0.4, 0.6, 0.8) else "#e2e8f0"
        dash = ' stroke-dasharray="3,3"' if tick in (0.4, 0.6, 0.8) else ""
        parts.append(f'<line x1="{tx:.1f}" y1="{plot_y0}" x2="{tx:.1f}" y2="{plot_y1}" stroke="{stroke}" stroke-width="1"{dash}/>')
        parts.append(f'<text x="{tx:.1f}" y="{plot_y1 + 18}" text-anchor="middle" class="tick">{tick:.1f}</text>')

    parts.append(f'<rect x="{plot_x0}" y="{plot_y0}" width="{plot_x1 - plot_x0}" height="{plot_y1 - plot_y0}" fill="none" stroke="#cbd5e1"/>')
    parts.append(f'<text x="{(plot_x0 + plot_x1) / 2:.1f}" y="{plot_y1 + 38}" text-anchor="middle" class="sublabel">Cohen\'s κ (Landis &amp; Koch, 1977 benchmarks)</text>')

    y_centers = [122, 172, 222]
    for (title, subtitle, rec, color), cy in zip(items, y_centers):
        kappa = float(rec["cohens_kappa"])
        lo, hi = rec["bootstrap_95_ci"]
        x_k, x_lo, x_hi = x_pos(kappa), x_pos(lo), x_pos(hi)

        parts.append(f'<text x="220" y="{cy - 2}" text-anchor="end" class="label">{escape(title)}</text>')
        parts.append(f'<text x="220" y="{cy + 13}" text-anchor="end" class="sublabel">{escape(subtitle)}</text>')
        parts.append(f'<line x1="{x_lo:.1f}" y1="{cy}" x2="{x_hi:.1f}" y2="{cy}" stroke="{color}" stroke-width="3.2" stroke-linecap="round"/>')
        parts.append(f'<line x1="{x_lo:.1f}" y1="{cy - 7}" x2="{x_lo:.1f}" y2="{cy + 7}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<line x1="{x_hi:.1f}" y1="{cy - 7}" x2="{x_hi:.1f}" y2="{cy + 7}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<circle cx="{x_k:.1f}" cy="{cy}" r="6.5" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
        parts.append(
            f'<text x="682" y="{cy + 4}" class="stat">{kappa:.2f}  <tspan class="sublabel">[{lo:.2f}, {hi:.2f}]</tspan></text>'
        )

    parts.append('<text x="28" y="318" class="footnote">Note: GenAI 95% CI [0.69, 0.88] overlaps Human Inter-Coder CI [0.58, 0.79] (comparable reliability),</text>')
    parts.append('<text x="28" y="336" class="footnote">and sits cleanly above Legacy Keyword NLP [0.32, 0.62].</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _build_fig2_error_asymmetry_pdv() -> str:
    """Two-panel figure: exact Clopper-Pearson error rates (Table 4.9) & weighted cost (Table 4.11)."""
    _, p_fisher = fisher_missed_damage_test(0, 36, 18, 36)
    g_miss_lo, g_miss_hi = clopper_pearson_ci(0, 36)
    n_miss_lo, n_miss_hi = clopper_pearson_ci(18, 36)
    g_fa_lo, g_fa_hi = clopper_pearson_ci(11, 304)
    n_fa_lo, n_fa_hi = clopper_pearson_ci(12, 304)
    cost_rows = compute_weighted_error_costs()

    w, h = 940, 448
    # Left panel: Error rates with exact Clopper-Pearson 95% CIs
    lx0, lx1 = 72, 440
    ly0, ly1 = 130, 330
    y_max_l = 90.0

    def ly(pct: float) -> float:
        return ly1 - (pct / y_max_l) * (ly1 - ly0)

    # Right panel: Weighted error cost across r (with horizontal margin inside borders)
    rx0, rx1 = 524, 898
    ry0, ry1 = 130, 330
    r_min, r_max = -0.5, 10.7
    y_max_r = 225.0

    def rx(r_val: float) -> float:
        return rx0 + ((r_val - r_min) / (r_max - r_min)) * (rx1 - rx0)

    def ry(cost: float) -> float:
        return ry1 - (cost / y_max_r) * (ry1 - ry0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="Error asymmetry and weighted error cost comparison">',
        "<defs>",
        '  <style type="text/css">',
        f"    text {{ font-family: {FONT_FAMILY}; }}",
        "    .title { font-size: 16px; font-weight: 700; fill: #0f172a; }",
        "    .subtitle { font-size: 12px; fill: #475569; }",
        "    .panel-title { font-size: 13px; font-weight: 700; fill: #0f172a; }",
        "    .tick { font-size: 10.5px; fill: #475569; }",
        "    .axis-label { font-size: 11px; fill: #475569; }",
        "    .val { font-size: 10.5px; font-weight: 700; fill: #0f172a; }",
        "    .annot { font-size: 10.5px; font-weight: 600; fill: #0f766e; }",
        "    .legend { font-size: 11.5px; font-weight: 600; fill: #1e293b; }",
        "    .footnote { font-size: 10.5px; fill: #64748b; }",
        "  </style>",
        "</defs>",
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>',
        '<text x="28" y="34" class="title">Figure 2. Asymmetric Error Profile and Cost Sensitivity (Tables 4.9 &amp; 4.11)</text>',
        '<text x="28" y="54" class="subtitle">Zero-shot GenAI eliminates missed-damage errors on the evaluation sample while keeping false alarms near the baseline</text>',
        # Legend (dedicated row with generous gap before panel titles)
        '<rect x="28" y="72" width="12" height="12" rx="2" fill="#0f766e"/>',
        '<text x="46" y="82" class="legend">Zero-Shot GenAI (Run 1)</text>',
        '<rect x="220" y="72" width="12" height="12" rx="2" fill="#b91c1c"/>',
        '<text x="238" y="82" class="legend">Legacy Keyword NLP (Appendix D)</text>',
        # Panel A header & grid
        f'<text x="{lx0}" y="114" class="panel-title">A. Error Rates (Exact 95% Clopper–Pearson CI)</text>',
    ]

    for pct in (0, 20, 40, 60, 80):
        yy = ly(pct)
        parts.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{lx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{pct}%</text>')
    parts.append(f'<rect x="{lx0}" y="{ly0}" width="{lx1 - lx0}" height="{ly1 - ly0}" fill="none" stroke="#cbd5e1"/>')

    # Grouped bars: Missed Damage & False Alarms
    bar_w = 40
    bars = [
        (lx0 + 40, 0.0, g_miss_lo * 100, g_miss_hi * 100, "#0f766e", "0.0%"),
        (lx0 + 100, 50.0, n_miss_lo * 100, n_miss_hi * 100, "#b91c1c", "50.0%"),
        (lx0 + 212, 11 / 304 * 100, g_fa_lo * 100, g_fa_hi * 100, "#0f766e", "3.6%"),
        (lx0 + 272, 12 / 304 * 100, n_fa_lo * 100, n_fa_hi * 100, "#b91c1c", "3.9%"),
    ]
    for bx, val, lo, hi, color, lbl in bars:
        by = ly(val)
        bh = ly1 - by
        if bh > 0:
            parts.append(f'<rect x="{bx}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="2" fill="{color}" fill-opacity="0.9"/>')
        cx = bx + bar_w / 2
        y_lo, y_hi = ly(lo), ly(hi)
        parts.append(f'<line x1="{cx:.1f}" y1="{y_lo:.1f}" x2="{cx:.1f}" y2="{y_hi:.1f}" stroke="#0f172a" stroke-width="1.6"/>')
        parts.append(f'<line x1="{cx - 6:.1f}" y1="{y_lo:.1f}" x2="{cx + 6:.1f}" y2="{y_lo:.1f}" stroke="#0f172a" stroke-width="1.6"/>')
        parts.append(f'<line x1="{cx - 6:.1f}" y1="{y_hi:.1f}" x2="{cx + 6:.1f}" y2="{y_hi:.1f}" stroke="#0f172a" stroke-width="1.6"/>')
        parts.append(f'<text x="{cx:.1f}" y="{y_hi - 8:.1f}" text-anchor="middle" class="val">{lbl}</text>')

    # Clean pill callout for Fisher's exact test well above the 50.0% label
    fisher_cx = lx0 + 90
    pill_w, pill_h = 162, 20
    pill_x = fisher_cx - pill_w / 2
    pill_y = 138
    parts.append(f'<rect x="{pill_x:.1f}" y="{pill_y}" width="{pill_w}" height="{pill_h}" rx="10" fill="#f0fdfa" stroke="#99f6e4" stroke-width="1"/>')
    parts.append(f'<text x="{fisher_cx:.1f}" y="{pill_y + 14}" text-anchor="middle" class="annot">Fisher\'s exact p = {p_fisher:.2e}</text>')

    parts.append(f'<text x="{lx0 + 90}" y="{ly1 + 20}" text-anchor="middle" class="axis-label">Missed Damage (n = 36)</text>')
    parts.append(f'<text x="{lx0 + 262}" y="{ly1 + 20}" text-anchor="middle" class="axis-label">False Alarms (n = 304)</text>')

    # Panel B header & grid
    parts.append(f'<text x="{rx0}" y="114" class="panel-title">B. Weighted Error Cost by Cost Ratio (r)</text>')
    for cost in (0, 50, 100, 150, 200):
        yy = ry(cost)
        parts.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{rx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{cost}</text>')
    for r_tick in (0, 1, 2, 5, 10):
        xx = rx(r_tick)
        parts.append(f'<line x1="{xx:.1f}" y1="{ry0}" x2="{xx:.1f}" y2="{ry1}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ry1 + 20}" text-anchor="middle" class="tick">{r_tick}</text>')
    parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rx1 - rx0}" height="{ry1 - ry0}" fill="none" stroke="#cbd5e1"/>')
    parts.append(f'<text x="{(rx0 + rx1) / 2:.1f}" y="{ry1 + 40}" text-anchor="middle" class="axis-label">Cost weight per missed damage relative to 1 false alarm (r)</text>')

    g_pts = " ".join(f"{rx(row['r']):.1f},{ry(row['genai_weighted_cost']):.1f}" for row in cost_rows)
    n_pts = " ".join(f"{rx(row['r']):.1f},{ry(row['nlp_weighted_cost']):.1f}" for row in cost_rows)
    parts.append(f'<polyline points="{n_pts}" fill="none" stroke="#b91c1c" stroke-width="2.6" stroke-linejoin="round"/>')
    parts.append(f'<polyline points="{g_pts}" fill="none" stroke="#0f766e" stroke-width="2.6" stroke-linejoin="round"/>')

    for row in cost_rows:
        xr = rx(row["r"])
        yg = ry(row["genai_weighted_cost"])
        yn = ry(row["nlp_weighted_cost"])
        parts.append(f'<circle cx="{xr:.1f}" cy="{yn:.1f}" r="4.5" fill="#b91c1c" stroke="#ffffff" stroke-width="1.5"/>')
        parts.append(f'<circle cx="{xr:.1f}" cy="{yg:.1f}" r="4.5" fill="#0f766e" stroke="#ffffff" stroke-width="1.5"/>')
        if row["r"] in (0, 5, 10):
            parts.append(f'<text x="{xr:.1f}" y="{yn - 10:.1f}" text-anchor="middle" class="val">{row["nlp_weighted_cost"]}</text>')
        if row["r"] == 10:
            parts.append(f'<text x="{xr:.1f}" y="{yg - 10:.1f}" text-anchor="middle" class="val">11</text>')

    parts.append('<text x="28" y="406" class="footnote">Source: Author\'s analysis of N = 340 blind-annotated apparel reviews (Karimi, 2026).</text>')
    parts.append('<text x="28" y="425" class="footnote">Weighted cost = false alarms + r × missed damages. At r = 10, Legacy NLP incurs 17.5× the error cost of GenAI.</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify thesis SVG figures.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if committed SVGs are out of date.")
    args = parser.parse_args()

    data = json.loads(TABLES_JSON.read_text(encoding="utf-8"))
    outputs = {
        FIGURES_DIR / "fig1_kappa_bootstrap_ci.svg": _build_fig1_kappa_ci(data),
        FIGURES_DIR / "fig2_error_asymmetry_pdv.svg": _build_fig2_error_asymmetry_pdv(),
    }

    if args.check:
        stale = []
        for path, expected in outputs.items():
            if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                stale.append(path.name)
        if stale:
            raise SystemExit(f"SVG figures are stale or missing: {stale}. Run `python3 scripts/generate_figures.py`.")
        print(f"OK: {len(outputs)} SVG figures match generator output byte-for-byte.")
        return

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for path, content in outputs.items():
        path.write_text(content, encoding="utf-8")
        print(f"Wrote {path.relative_to(REPO_ROOT)} ({len(content)} bytes)")


if __name__ == "__main__":
    main()
