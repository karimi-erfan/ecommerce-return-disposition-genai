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
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from .reliability_stats import LABELS, cohens_kappa

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = REPO_ROOT / "prompts" / "system_prompt.txt"
SAMPLE_CSV_PATH = REPO_ROOT / "data" / "appendix_b_sample.csv"
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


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


def _build_request_payload(
    review_text: str,
    model: str,
    system_prompt: str,
    base_url: str,
    reasoning_effort: Optional[str] = None,
) -> Dict[str, object]:
    """Build chat-completions payload compatible with both OpenRouter and OpenAI APIs."""
    payload: Dict[str, object] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": review_text.strip()},
        ],
        "response_format": {"type": "json_object"},
    }
    if reasoning_effort and reasoning_effort.lower() != "none":
        if "openrouter.ai" in base_url.lower():
            payload["reasoning"] = {"effort": reasoning_effort}
        else:
            payload["reasoning_effort"] = reasoning_effort
    return payload


def classify_single_review(
    review_text: str,
    api_key: str,
    model: str = "openai/gpt-6-luna",
    base_url: str = "https://openrouter.ai/api/v1/chat/completions",
    reasoning_effort: Optional[str] = None,
    system_prompt: Optional[str] = None,
    timeout_sec: int = 60,
    max_retries: int = 3,
    backoff_base_sec: float = 1.5,
) -> Dict[str, str]:
    """
    Classify one review in an isolated stateless request (no conversation history).

    Retries transient HTTP 429 / 5xx and network errors with exponential backoff.
    """
    prompt = system_prompt or load_system_prompt()
    payload = _build_request_payload(
        review_text=review_text,
        model=model,
        system_prompt=prompt,
        base_url=base_url,
        reasoning_effort=reasoning_effort,
    )

    encoded = json.dumps(payload).encode("utf-8")
    last_exc: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(
            base_url,
            data=encoded,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return parse_classifier_json(content)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in _RETRYABLE_STATUS_CODES or attempt == max_retries:
                raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt == max_retries:
                raise
        time.sleep(backoff_base_sec * (2 ** (attempt - 1)))

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Classification failed unexpectedly without exception.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stateless zero-shot disposition classifier (Karimi, 2026)."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=SAMPLE_CSV_PATH,
        help="Input CSV containing id and review_text columns.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("DISPOSITION_MODEL", "openai/gpt-6-luna"),
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get(
            "DISPOSITION_API_URL", "https://openrouter.ai/api/v1/chat/completions"
        ),
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("high", "medium", "low", "none"),
        default="none",
        help="Optional reasoning_effort API parameter (default: none for broad compatibility).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Independent stateless runs per review (use 2 to measure self-consistency).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSONL path to save structured predictions.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate prompt and sample schema without calling an API.",
    )
    args = parser.parse_args()

    if args.runs < 1:
        raise SystemExit("--runs must be >= 1.")

    prompt = load_system_prompt()
    with args.csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    if args.dry_run:
        print(
            f"Loaded Appendix A system prompt ({len(prompt)} chars) and "
            f"{len(rows)} sample rows from {args.csv.name} (runs={args.runs})."
        )
        return

    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENROUTER_API_KEY or OPENAI_API_KEY (or pass --dry-run).")

    reasoning = None if args.reasoning_effort == "none" else args.reasoning_effort
    records: List[Dict[str, object]] = []
    run_labels: Dict[int, List[str]] = {r: [] for r in range(1, args.runs + 1)}

    for run_idx in range(1, args.runs + 1):
        for row in rows:
            result = classify_single_review(
                review_text=row["review_text"],
                api_key=api_key,
                model=args.model,
                base_url=args.base_url,
                reasoning_effort=reasoning,
                system_prompt=prompt,
            )
            consensus = row.get("final_consensus", "N/A")
            run_labels[run_idx].append(result["category"])
            records.append(
                {
                    "id": row["id"],
                    "run": run_idx,
                    "category": result["category"],
                    "justification": result["justification"],
                    "consensus": consensus,
                }
            )
            print(
                f"[run {run_idx}] {row['id']}: {result['category']} "
                f"(consensus: {consensus}) -> {result['justification']}"
            )

    if args.runs >= 2:
        r1, r2 = run_labels[1], run_labels[2]
        raw_agree = sum(1 for a, b in zip(r1, r2) if a == b) / len(r1)
        kappa = cohens_kappa(r1, r2)
        print(
            f"\nSelf-consistency (Run 1 vs. Run 2, n={len(r1)}): "
            f"raw = {raw_agree * 100:.2f}% | kappa = {kappa:.2f}"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Saved {len(records)} structured predictions to {args.output}")


if __name__ == "__main__":
    main()
