"""
Predictive Disposition Value (PDV) and cost-asymmetry evaluation (Sections 4.4, 4.7 & 4.8).

Implements the conservative lower-bound repeat-return cost calculation anchored
to Optoro (2024) (26.5% of item value per return-processing cycle), the item-value
sensitivity schedule (Table 4.12), and the cost-ratio schedule (Table 4.11).
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, List, Sequence

OPTORO_RETURN_PROCESSING_SHARE: float = 0.265
DEFAULT_ITEM_VALUE_USD: float = 50.0
CO2_KG_PER_KG_GARMENT_REUSED: float = 25.0
ASSUMED_GARMENT_WEIGHT_KG: float = 0.4


def round_half_up(value: float, ndigits: int = 2) -> float:
    """Standard half-up decimal rounding matching published thesis tables (e.g. 6.625 -> 6.63)."""
    quantum = Decimal("1").scaleb(-ndigits)
    return float(Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP))


def repeat_return_cost_floor(
    item_value_usd: float = DEFAULT_ITEM_VALUE_USD,
    processing_share: float = OPTORO_RETURN_PROCESSING_SHARE,
) -> float:
    """Conservative cost floor per missed-damage repeat-return cycle (Section 4.4)."""
    return round_half_up(item_value_usd * processing_share, 2)


def compute_pdv_sensitivity(
    item_values_usd: Sequence[float] = (25.0, 50.0, 75.0, 100.0),
    nlp_missed_count: int = 18,
    genai_missed_count: int = 0,
    total_damaged: int = 36,
    processing_share: float = OPTORO_RETURN_PROCESSING_SHARE,
) -> List[Dict[str, float]]:
    """Reproduce Table 4.12 item-value sensitivity of avoidable repeat-return costs."""
    if total_damaged <= 0:
        raise ValueError("total_damaged must be positive.")
    rows: List[Dict[str, float]] = []
    nlp_missed_rate = nlp_missed_count / total_damaged
    genai_missed_rate = genai_missed_count / total_damaged

    for val in item_values_usd:
        unit_cost = val * processing_share
        rows.append(
            {
                "item_value_usd": float(val),
                "cost_per_repeat_return_usd": round_half_up(unit_cost, 2),
                "nlp_sample_cost_usd": round_half_up(nlp_missed_count * unit_cost, 2),
                "nlp_per_100_damaged_usd": round_half_up(100.0 * nlp_missed_rate * unit_cost, 2),
                "genai_sample_cost_usd": round_half_up(genai_missed_count * unit_cost, 2),
                "genai_per_100_damaged_usd": round_half_up(100.0 * genai_missed_rate * unit_cost, 2),
            }
        )
    return rows


def compute_weighted_error_costs(
    genai_false_alarms: int = 11,
    genai_missed_damages: int = 0,
    nlp_false_alarms: int = 12,
    nlp_missed_damages: int = 18,
    cost_ratios: Sequence[int] = (0, 1, 2, 5, 10),
) -> List[Dict[str, object]]:
    """Reproduce Table 4.11 weighted error cost across missed-damage cost ratios r."""
    rows: List[Dict[str, object]] = []
    for r in cost_ratios:
        genai_cost = genai_false_alarms + r * genai_missed_damages
        nlp_cost = nlp_false_alarms + r * nlp_missed_damages
        if genai_cost < nlp_cost:
            winner = "GenAI"
        elif nlp_cost < genai_cost:
            winner = "NLP baseline"
        else:
            winner = "Tie"
        rows.append(
            {
                "r": int(r),
                "genai_weighted_cost": int(genai_cost),
                "nlp_weighted_cost": int(nlp_cost),
                "lower_cost_method": winner,
            }
        )
    return rows


def illustrative_unnecessary_disposal_co2(
    false_severe_count: int,
    total_resellable: int = 304,
) -> Dict[str, float]:
    """Illustrative CO2 estimate for Resellable items misclassified as Severe Damage (Sections 4.4 & 4.7)."""
    if total_resellable <= 0:
        raise ValueError("total_resellable must be positive.")
    co2_per_garment = CO2_KG_PER_KG_GARMENT_REUSED * ASSUMED_GARMENT_WEIGHT_KG
    rate = false_severe_count / total_resellable
    return {
        "false_severe_rate": rate,
        "sample_co2_kg": false_severe_count * co2_per_garment,
        "per_100_resellable_co2_kg": 100.0 * rate * co2_per_garment,
    }
