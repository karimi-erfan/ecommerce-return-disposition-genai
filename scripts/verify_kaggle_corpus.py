#!/usr/bin/env python3
"""
Verify the external Kaggle source corpus locally without redistributing raw data.

Expected input file (download directly from Kaggle):
  https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
  Filename: Womens Clothing E-Commerce Reviews.csv

Checks total row count (23,486), non-empty review count (22,641), department and
star-rating distributions, and Appendix D keyword-baseline prevalence on the
full non-empty corpus and the low-rated / non-recommended subset.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.legacy_nlp_baseline import classify_legacy_nlp


def verify_corpus(csv_path: Path) -> int:
    if not csv_path.is_file():
        print(f"ERROR: file not found: {csv_path}", file=sys.stderr)
        return 1

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    required = {"Review Text", "Rating", "Recommended IND", "Department Name"}
    if not rows or not required.issubset(rows[0].keys()):
        missing = sorted(required - set(rows[0].keys() if rows else ()))
        print(f"ERROR: missing expected columns: {missing}", file=sys.stderr)
        return 1

    non_empty = [r for r in rows if (r.get("Review Text") or "").strip()]
    dept_counts = Counter((r.get("Department Name") or "(blank)") for r in rows)
    rating_counts = Counter((r.get("Rating") or "(blank)") for r in rows)

    nlp_hits = 0
    low_total = 0
    low_hits = 0
    for row in non_empty:
        pred, _ = classify_legacy_nlp(row["Review Text"], variant="A_original")
        is_hit = pred != "Resellable"
        if is_hit:
            nlp_hits += 1
        if row.get("Rating") in {"1", "2"} or row.get("Recommended IND") == "0":
            low_total += 1
            if is_hit:
                low_hits += 1

    print(f"Source file:                 {csv_path.name}")
    print(f"Total rows:                  {len(rows):,} (thesis expected: 23,486)")
    print(f"Non-empty Review Text rows:  {len(non_empty):,} (thesis expected: 22,641)")
    print("\nDepartment counts (all rows):")
    for dept, count in dept_counts.most_common():
        print(f"  {dept:<12}: {count:>6,}")
    print("\nStar-rating counts (all rows):")
    for rating in sorted(rating_counts):
        print(f"  Rating {rating:<6}: {rating_counts[rating]:>6,}")

    print("\nAppendix D legacy keyword baseline prevalence (non-empty reviews):")
    print(f"  All non-empty reviews:     {nlp_hits:,} / {len(non_empty):,} ({nlp_hits / len(non_empty) * 100:.2f}%)")
    if low_total:
        print(
            "  Low-rated / not rec.:      "
            f"{low_hits:,} / {low_total:,} ({low_hits / low_total * 100:.2f}%)"
        )
    print(
        "\nNote: The raw Kaggle CSV is verified locally only and is not redistributed "
        "in this repository."
    )

    return 0 if len(rows) == 23486 and len(non_empty) == 22641 else 2


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify counts and Appendix D prevalence on the external Kaggle corpus."
    )
    parser.add_argument(
        "--kaggle-csv",
        type=Path,
        required=True,
        help="Local path to 'Womens Clothing E-Commerce Reviews.csv'.",
    )
    args = parser.parse_args()
    raise SystemExit(verify_corpus(args.kaggle_csv))


if __name__ == "__main__":
    main()
