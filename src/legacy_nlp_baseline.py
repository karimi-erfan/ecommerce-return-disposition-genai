"""
Rule-based legacy NLP baseline and keyword sensitivity variants (Section 3.5 & Appendix D).

Matches the exact specification in Appendix D of Karimi (2026):
- Case-insensitive matching.
- Single-word terms without apostrophes match on word boundaries (so "hole" does
  not match inside "keyhole", whereas two-word "key hole" triggers "hole").
- Multi-word phrases and terms containing apostrophes match as substrings.
- Severe Damage terms are evaluated first, followed by Minor Damage terms;
  reviews matching neither default to Resellable.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Tuple

SEVERE_TERMS_ORIGINAL: Tuple[str, ...] = (
    "rip",
    "ripped",
    "ripping",
    "tore",
    "torn",
    "hole",
    "holes",
    "unravel",
    "unraveled",
    "unraveling",
    "ruined",
    "unwearable",
    "shredded",
    "destroyed",
    "falling apart",
    "fell apart",
    "not fixable",
    "can't fix",
    "cannot fix",
    "can't be fixed",
    "cannot be fixed",
    "disintegrated",
    "disintegrating",
)

MINOR_TERMS_ORIGINAL: Tuple[str, ...] = (
    "snag",
    "snagged",
    "pilling",
    "pills",
    "pilled",
    "loose thread",
    "missing button",
    "loose button",
    "button fell off",
    "loose stitch",
    "loose stitching",
    "loose seam",
    "small stain",
    "came loose",
)

# Table 4.5 sensitivity variants (A = original Appendix D list, B-E = specification checks)
KEYWORD_VARIANTS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "A_original": {
        "severe": SEVERE_TERMS_ORIGINAL,
        "minor": MINOR_TERMS_ORIGINAL,
    },
    "B_remove_tense_blind": {
        "severe": tuple(
            t for t in SEVERE_TERMS_ORIGINAL if t not in {"ruined", "falling apart"}
        ),
        "minor": MINOR_TERMS_ORIGINAL,
    },
    "C_add_extra_terms": {
        "severe": SEVERE_TERMS_ORIGINAL + ("defective", "damaged"),
        "minor": MINOR_TERMS_ORIGINAL + ("stained", "worn"),
    },
    "D_remove_hole": {
        "severe": tuple(t for t in SEVERE_TERMS_ORIGINAL if t not in {"hole", "holes"}),
        "minor": MINOR_TERMS_ORIGINAL,
    },
    "E_minimal": {
        "severe": ("rip", "ripped", "ripping", "tear", "tore", "torn", "hole", "holes"),
        "minor": ("snag", "snagged", "pilling", "pills", "pilled"),
    },
}

_CompiledRule = Tuple[str, Optional[re.Pattern[str]]]


def _compile_terms(terms: Iterable[str]) -> Tuple[_CompiledRule, ...]:
    """Pre-compile Appendix D matchers (substring for phrases/apostrophes, regex otherwise)."""
    compiled: List[_CompiledRule] = []
    for term in terms:
        term_lower = term.lower().strip()
        if " " in term_lower or "'" in term_lower:
            compiled.append((term_lower, None))
        else:
            compiled.append((term_lower, re.compile(rf"\b{re.escape(term_lower)}\b")))
    return tuple(compiled)


_COMPILED_VARIANTS: Dict[str, Dict[str, Tuple[_CompiledRule, ...]]] = {
    name: {
        "severe": _compile_terms(spec["severe"]),
        "minor": _compile_terms(spec["minor"]),
    }
    for name, spec in KEYWORD_VARIANTS.items()
}


def _match_first(text_lower: str, rules: Tuple[_CompiledRule, ...]) -> Optional[str]:
    for term_lower, pattern in rules:
        if pattern is None:
            if term_lower in text_lower:
                return term_lower
        elif pattern.search(text_lower) is not None:
            return term_lower
    return None


def classify_legacy_nlp(
    review_text: str,
    variant: str = "A_original",
) -> Tuple[str, str]:
    """
    Classify a single review with the legacy keyword baseline.

    Returns (predicted_category, matched_term_or_empty).
    """
    if variant not in _COMPILED_VARIANTS:
        raise KeyError(f"Unknown keyword variant '{variant}'. Valid: {list(KEYWORD_VARIANTS)}")

    spec = _COMPILED_VARIANTS[variant]
    text_lower = (review_text or "").lower()

    severe_hit = _match_first(text_lower, spec["severe"])
    if severe_hit is not None:
        return "Severe Damage", severe_hit

    minor_hit = _match_first(text_lower, spec["minor"])
    if minor_hit is not None:
        return "Minor Damage", minor_hit

    return "Resellable", ""


def classify_batch_legacy_nlp(
    reviews: Iterable[str],
    variant: str = "A_original",
) -> List[str]:
    """Classify an iterable of review texts and return predicted disposition labels."""
    return [classify_legacy_nlp(text, variant=variant)[0] for text in reviews]
