"""Standalone pharmacy offer scoring utilities.

Initial composite weights are product design choices informed by survey findings
and product considerations, not statistically estimated weights. Survey Q6
reported that 60/66 respondents (90.9%) had encountered pharmacy price
differences. Q7 reported that 37/66 (56.1%) check NAFDAC registration, 19/66
(28.8%) rely on recommendations/reputation, and 9/66 (13.6%) check pharmacy
licensing. Q7 allowed multiple selections, so these percentages overlap. The
findings support showing price comparisons and verification information; they do
not establish exact scoring weights. Q2 and Q3 are separate telehealth insights
and are not used to set pharmacy ranking weights.

Functions return score breakdowns so callers can explain included components.
Verification state is one of ``verified``, ``not_verified``, or ``unknown``.
Unknown inputs are omitted and the remaining component weights are renormalised.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

WEIGHTS = {
    "price": 0.35,
    "verification": 0.35,
    "vendor_rating": 0.20,
    "distance": 0.10,
}


def _number(value: Any) -> float | None:
    """Return a finite numeric value, excluding booleans and invalid values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _normalise_status(value: Any) -> str:
    if isinstance(value, bool):
        return "verified" if value else "not_verified"
    if value is None:
        return "unknown"
    status = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return status if status in {"verified", "not_verified", "unknown"} else "unknown"


def _weighted_score(components: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    applicable = {name: item for name, item in components.items() if item["score"] is not None}
    raw_total = sum(item["weight"] for item in applicable.values())
    if raw_total <= 0:
        return {"score": None, "components": dict(components), "applicable_weight": 0.0}
    score = sum(item["score"] * item["weight"] for item in applicable.values()) / raw_total
    details = {}
    for name, item in components.items():
        details[name] = {**item, "normalised_weight": item["weight"] / raw_total if item["score"] is not None else 0.0}
    return {
        "score": round(score, 4),
        "components": details,
        "applicable_weight": round(raw_total, 6),
    }


def calculate_verification_score(
    pharmacy_license: Any = "unknown",
    medicine_registration: Any = "unknown",
    *,
    catalog_match: bool | None = None,
    catalog_registration_status: Any = None,
) -> dict[str, Any]:
    """Score licence and medicine registration (50 points each).

    ``medicine_registration`` is retained for API compatibility but is not
    evidence by itself. Medicine verification requires both an explicit reliable
    catalogue match and an active catalogue registration status. Missing evidence
    is unknown; an explicit inactive status is not verified, while other
    unavailable or inconclusive catalogue states remain unknown.
    """
    license_state = _normalise_status(pharmacy_license)
    catalog_status = (
        str(catalog_registration_status).strip().lower()
        if catalog_registration_status is not None
        else ""
    )
    if catalog_match is not True or not catalog_status:
        medicine_state = "unknown"
        medicine_reason = "A reliable catalogue match and active registration status are required."
    elif catalog_status == "active":
        medicine_state = "verified"
        medicine_reason = f"Catalogue registration status: {catalog_registration_status}."
    elif catalog_status == "inactive":
        medicine_state = "not_verified"
        medicine_reason = f"Catalogue registration status does not support verification: {catalog_registration_status}."
    else:
        medicine_state = "unknown"
        medicine_reason = f"Catalogue registration status is inconclusive: {catalog_registration_status}."

    raw = {
        "pharmacy_license": {"status": license_state, "score": 100.0 if license_state == "verified" else 0.0 if license_state == "not_verified" else None, "weight": 50.0},
        "medicine_registration": {"status": medicine_state, "score": 100.0 if medicine_state == "verified" else 0.0 if medicine_state == "not_verified" else None, "weight": 50.0, "reason": medicine_reason},
    }
    available = [item for item in raw.values() if item["score"] is not None]
    total_weight = sum(item["weight"] for item in available)
    if not total_weight:
        return {"score": None, "components": raw, "applicable_weight": 0.0}
    score = sum(item["score"] * item["weight"] for item in available) / total_weight
    for item in raw.values():
        item["normalised_weight"] = item["weight"] / total_weight if item["score"] is not None else 0.0
    return {"score": round(score, 4), "components": raw, "applicable_weight": total_weight / 100}


def calculate_trust_score(
    pharmacy_license: Any = "unknown",
    medicine_registration: Any = "unknown",
    *,
    catalog_match: bool | None = None,
    catalog_registration_status: Any = None,
) -> dict[str, Any]:
    """Return the verification trust score, separate from offer ranking."""
    result = calculate_verification_score(
        pharmacy_license,
        medicine_registration,
        catalog_match=catalog_match,
        catalog_registration_status=catalog_registration_status,
    )
    return {**result, "basis": "verification_only"}


def calculate_composite_score(
    offer: Mapping[str, Any],
    eligible_offers: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Calculate an offer's weighted score, omitting unavailable components.

    Recognised fields are ``price_ngn`` (or ``price``), ``vendor_rating``,
    ``distance_km`` (or ``distance``), ``pharmacy_license`` (or
    ``pharmacy_license_status``), ``medicine_registration`` (or
    ``medicine_registration_status``), ``catalog_match``, and
    ``catalog_registration_status``. Prices must be finite and positive;
    ratings must be in [0, 5]. Distance is non-negative. Relative price and
    distance baselines are calculated across ``eligible_offers`` (or this offer
    alone when no set is supplied).
    """
    offers = list(eligible_offers) if eligible_offers is not None else [offer]
    valid_baseline_offers = [
        row for row in offers
        if (lambda value: value is not None and value > 0)(_number(row.get("price_ngn", row.get("price"))))
    ]
    is_eligible = eligible_offers is None or offer in offers
    prices = [_number(row.get("price_ngn", row.get("price"))) for row in valid_baseline_offers]
    valid_prices = [value for value in prices if value is not None and value > 0]
    price = _number(offer.get("price_ngn", offer.get("price")))
    price_score = (min(valid_prices) / price * 100) if price is not None and price > 0 and valid_prices else None

    ratings = _number(offer.get("vendor_rating"))
    rating_score = ratings * 20 if ratings is not None and 0 <= ratings <= 5 else None

    distance = _number(offer.get("distance_km", offer.get("distance")))
    distances = [_number(row.get("distance_km", row.get("distance"))) for row in valid_baseline_offers]
    valid_distances = [value for value in distances if value is not None and value >= 0]
    max_distance = max(valid_distances) if valid_distances else None
    if distance is None or distance < 0 or max_distance is None:
        distance_score = None
    elif max_distance == 0:
        distance_score = 100.0 if distance == 0 else 0.0
    else:
        distance_score = (max_distance - distance) / max_distance * 100
    if distance_score is not None:
        distance_score = min(100.0, max(0.0, distance_score))

    trust = calculate_trust_score(
        offer.get("pharmacy_license", offer.get("pharmacy_license_status", "unknown")),
        offer.get("medicine_registration", offer.get("medicine_registration_status", "unknown")),
        catalog_match=offer.get("catalog_match"),
        catalog_registration_status=offer.get("catalog_registration_status"),
    )
    components = {
        "price": {"score": round(min(100.0, max(0.0, price_score)), 4) if price_score is not None else None, "weight": WEIGHTS["price"], "basis": "lowest valid eligible price / offer price"},
        "verification": {"score": trust["score"], "weight": WEIGHTS["verification"], "basis": "mean of known licence and medicine registration checks"},
        "vendor_rating": {"score": round(rating_score, 4) if rating_score is not None else None, "weight": WEIGHTS["vendor_rating"], "basis": "five-point rating multiplied by 20"},
        "distance": {"score": round(distance_score, 4) if distance_score is not None else None, "weight": WEIGHTS["distance"], "basis": "(maximum valid eligible distance - offer distance) / maximum"},
    }
    result = _weighted_score(components)
    if not is_eligible or price is None or price <= 0:
        result["score"] = None
        result["eligible"] = bool(is_eligible and price is not None and price > 0)
    else:
        result["eligible"] = True
    result["trust_score"] = trust
    result["weights"] = dict(WEIGHTS)
    return result


def rank_by_weighted_score(offers: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return eligible offers in descending composite-score order.

    An offer is eligible for ranking when it has a valid positive price. Ties
    preserve input order. Invalid prices are retained at the end with no score
    so the caller can inspect them, but never influence relative baselines.
    """
    rows = list(offers)
    eligible = [row for row in rows if (lambda n: n is not None and n > 0)(_number(row.get("price_ngn", row.get("price"))))]
    scored = []
    for index, row in enumerate(rows):
        result = calculate_composite_score(row, eligible)
        scored.append({**dict(row), "composite_score": result["score"], "score_breakdown": result, "_input_order": index})
    scored.sort(
        key=lambda row: (
            _number(row.get("price_ngn", row.get("price"))) is not None
            and _number(row.get("price_ngn", row.get("price"))) > 0,
            row["composite_score"] is not None,
            row["composite_score"] or 0,
        ),
        reverse=True,
    )
    # Stable sorting keeps original order for tied scores; invalid/unscored rows retain order.
    for row in scored:
        row.pop("_input_order", None)
    return scored
