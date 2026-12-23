"""
Stateless zero-shot LLM disposition classifier (Section 3.4 & Appendix A).

Sends each customer review in an isolated, zero-history API request with the
verbatim Appendix A system prompt and validates the two-field JSON response:
  {"category": "Resellable" | "Minor Damage" | "Severe Damage", "justification": "..."}

Compatible with OpenAI and OpenRouter chat-completions endpoints via standard
library HTTPS (no third-party SDK lock-in).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, Optional
import urllib.request

from .reliability_stats import LABELS

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = REPO_ROOT / "prompts" / "system_prompt.txt"
SAMPLE_CSV_PATH = REPO_ROOT / "data" / "appendix_b_sample.csv"


def load_system_prompt(path: Path = PROMPT_PATH) -> str:
    """Read the verbatim Appendix A system prompt."""
    return path.read_text(encoding="utf-8").strip()


def parse_classifier_json(raw_content: str) -> Dict[str, str]:
    """Extract and validate the two-field JSON classification output."""
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    parsed = json.loads(cleaned)
    category = parsed.get("category", "")
    justification = parsed.get("justification", "")
    if category not in LABELS:
        raise ValueError(f"Invalid disposition category '{category}'. Expected one of {LABELS}.")
    if not isinstance(justification, str) or not justification.strip():
        raise ValueError("Missing one-sentence justification string.")
    return {"category": category, "justification": justification.strip()}


def classify_single_review(
    review_text: str,
    api_key: str,
    model: str = "openai/gpt-4o-mini",
    base_url: str = "https://openrouter.ai/api/v1/chat/completions",
    reasoning_effort: Optional[str] = "high",
    system_prompt: Optional[str] = None,
    timeout_sec: int = 60,
) -> Dict[str, str]:
    """
    Classify one review in an isolated stateless request (no conversation history).
    """
    prompt = system_prompt or load_system_prompt()
    payload: Dict[str, object] = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": review_text.strip()},
        ],
        "response_format": {"type": "json_object"},
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    return parse_classifier_json(content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stateless zero-shot disposition classifier (Karimi, 2026).")
    parser.add_argument("--csv", type=Path, default=SAMPLE_CSV_PATH, help="Input CSV containing id and review_text.")
    parser.add_argument("--model", default=os.environ.get("DISPOSITION_MODEL", "openai/gpt-4o-mini"))
    parser.add_argument(
        "--base-url",
        default=os.environ.get("DISPOSITION_API_URL", "https://openrouter.ai/api/v1/chat/completions"),
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate prompt and sample schema without calling an API.")
    args = parser.parse_args()

    prompt = load_system_prompt()
    with args.csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    if args.dry_run:
        print(f"Loaded Appendix A system prompt ({len(prompt)} chars) and {len(rows)} sample rows from {args.csv.name}.")
        return

    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENROUTER_API_KEY or OPENAI_API_KEY (or pass --dry-run).")

    for row in rows:
        result = classify_single_review(
            review_text=row["review_text"],
            api_key=api_key,
            model=args.model,
            base_url=args.base_url,
        )
        print(f"{row['id']}: {result['category']} (consensus: {row.get('final_consensus', 'N/A')}) -> {result['justification']}")


if __name__ == "__main__":
    main()
