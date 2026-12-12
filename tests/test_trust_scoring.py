import pytest

from app.services.trust_scoring import (
    WEIGHTS,
    calculate_composite_score,
    calculate_trust_score,
    calculate_verification_score,
    rank_by_weighted_score,
)


def test_fully_verified_pharmacy_scores_100():
    result = calculate_verification_score(
        "verified", "verified", catalog_match=True,
        catalog_registration_status="ACTIVE",
    )
    assert result["score"] == 100
    assert result["applicable_weight"] == 1


def test_partially_verified_pharmacy_excludes_unknown_component():
    result = calculate_verification_score(
        "verified", "verified", catalog_match=True,
    )
    assert result["score"] == 100
    assert result["components"]["medicine_registration"]["normalised_weight"] == 0


def test_unknown_verification_is_not_assumed_unverified():
    result = calculate_verification_score()
    assert result["score"] is None
    assert result["components"]["pharmacy_license"]["status"] == "unknown"
    assert result["components"]["medicine_registration"]["status"] == "unknown"


def test_active_catalogue_match_awards_medicine_verification_points():
    result = calculate_verification_score(
        "unknown", catalog_match=True, catalog_registration_status="aCtIvE"
    )
    assert result["score"] == 100
    assert result["components"]["medicine_registration"]["status"] == "verified"


def test_missing_catalogue_status_does_not_award_medicine_points():
    result = calculate_verification_score(
        "unknown", "verified", catalog_match=True
    )
    assert result["score"] is None
    assert result["components"]["medicine_registration"]["score"] is None
    assert result["components"]["medicine_registration"]["status"] == "unknown"


def test_inactive_registration_does_not_award_medicine_points():
    result = calculate_verification_score(
        "verified", catalog_match=True, catalog_registration_status="Inactive"
    )
    assert result["score"] == 50
    assert result["components"]["medicine_registration"]["score"] == 0
    assert result["components"]["medicine_registration"]["status"] == "not_verified"


def test_caller_verified_state_without_active_catalogue_evidence_is_ignored():
    result = calculate_verification_score(
        "unknown", "verified", catalog_match=True,
        catalog_registration_status="pending",
    )
    assert result["components"]["medicine_registration"]["score"] is None
    assert result["components"]["medicine_registration"]["status"] == "unknown"


def test_medicine_registration_requires_reliable_catalogue_match():
    no_match = calculate_verification_score("unknown", "verified", catalog_match=False)
    assert no_match["score"] is None
    assert no_match["components"]["medicine_registration"]["status"] == "unknown"

def test_invalid_or_missing_prices_are_excluded():
    valid = {"price_ngn": 20}
    invalid = {"price_ngn": 0}
    missing = {}
    result = calculate_composite_score(invalid, [valid, invalid, missing])
    assert result["components"]["price"]["score"] is None
    assert result["score"] is None


@pytest.mark.parametrize("price", [None, 0, -1, "bad", float("inf"), float("nan")])
def test_invalid_price_never_receives_composite_score(price):
    result = calculate_composite_score(
        {"price_ngn": price, "vendor_rating": 5, "distance_km": 0}
    )
    assert result["score"] is None


def test_price_score_is_proportional_to_cheapest_valid_offer():
    cheap = {"price_ngn": 50}
    offer = {"price_ngn": 100}
    result = calculate_composite_score(offer, [cheap, offer])
    assert result["components"]["price"]["score"] == 50


def test_missing_vendor_rating_is_excluded_and_weights_renormalise():
    offer = {
        "price_ngn": 100,
        "distance_km": 0,
        "pharmacy_license": "verified",
        "catalog_match": True,
        "catalog_registration_status": "active",
    }
    result = calculate_composite_score(offer)
    assert result["components"]["vendor_rating"]["score"] is None
    assert result["applicable_weight"] == pytest.approx(0.8)
    assert result["components"]["price"]["normalised_weight"] == pytest.approx(0.35 / 0.8)


def test_rating_must_be_within_five_point_scale():
    result = calculate_composite_score({"price_ngn": 10, "vendor_rating": 6})
    assert result["components"]["vendor_rating"]["score"] is None


def test_zero_distances_are_scored_safely():
    one = {"price_ngn": 10, "distance_km": 0}
    result = calculate_composite_score(one, [one, {"price_ngn": 20, "distance_km": 0}])
    assert result["components"]["distance"]["score"] == 100


def test_positive_offer_distance_scores_zero_against_zero_distance_baseline():
    baseline = {"price_ngn": 10, "distance_km": 0}
    offer = {"price_ngn": 10, "distance_km": 2}
    result = calculate_composite_score(offer, [baseline])
    assert result["components"]["distance"]["score"] == 0


def test_composite_score_uses_all_four_initial_weights():
    offer = {
        "price_ngn": 100,
        "distance_km": 2,
        "vendor_rating": 4,
        "pharmacy_license": "verified",
        "medicine_registration": "verified",
        "catalog_match": True,
        "catalog_registration_status": "active",
    }
    result = calculate_composite_score(offer, [offer, {"price_ngn": 100, "distance_km": 2}])
    assert result["score"] == 86
    assert result["applicable_weight"] == 1
    assert result["weights"] == WEIGHTS
    assert result["trust_score"]["score"] == 100


def test_trust_score_is_separate_verification_score():
    result = calculate_trust_score("not_verified", "unknown")
    assert result["score"] == 0
    assert result["basis"] == "verification_only"


def test_distance_missing_and_all_missing_components_have_no_score():
    result = calculate_composite_score({"price_ngn": None, "distance_km": None})
    assert result["components"]["distance"]["score"] is None
    assert result["score"] is None


def test_distance_score_is_clamped_at_zero_for_offer_outside_baseline():
    baseline = {"price_ngn": 10, "distance_km": 10}
    outside = {"price_ngn": 20, "distance_km": 20}
    result = calculate_composite_score(outside, [baseline])
    assert result["components"]["distance"]["score"] == 0
    assert result["score"] is None


def test_price_score_is_clamped_at_100_for_offer_outside_baseline():
    baseline = {"price_ngn": 20}
    outside = {"price_ngn": 10}
    result = calculate_composite_score(outside, [baseline])
    assert result["components"]["price"]["score"] == 100
    assert result["score"] is None


def test_offer_outside_eligible_set_gets_no_recommendation_score():
    eligible = {"id": "eligible", "price_ngn": 20}
    ineligible = {"id": "ineligible", "price_ngn": 10}
    result = calculate_composite_score(ineligible, [eligible])
    assert result["eligible"] is False
    assert result["score"] is None


def test_weighted_ranking_order_ties_and_invalid_price_edge_case():
    offers = [
        {"id": "low", "price_ngn": 100, "vendor_rating": 1},
        {"id": "high", "price_ngn": 50, "vendor_rating": 5},
        {"id": "tie-a", "price_ngn": 75, "vendor_rating": 3},
        {"id": "tie-b", "price_ngn": 75, "vendor_rating": 3},
        {"id": "bad", "price_ngn": "invalid", "vendor_rating": 5},
    ]
    ranked = rank_by_weighted_score(offers)
    ids = [row["id"] for row in ranked]
    assert ids.index("high") < ids.index("tie-a") < ids.index("tie-b") < ids.index("low")
    assert ids[-1] == "bad"
    assert ranked[-1]["composite_score"] is None


def test_multiple_invalid_price_offers_keep_original_order_at_bottom():
    offers = [
        {"id": "scored", "price_ngn": 1, "vendor_rating": 5},
        {"id": "missing", "vendor_rating": 5},
        {"id": "zero", "price_ngn": 0},
        {"id": "negative", "price_ngn": -2},
    ]
    ranked = rank_by_weighted_score(offers)
    assert [row["id"] for row in ranked] == ["scored", "missing", "zero", "negative"]
    assert all(row["composite_score"] is None for row in ranked[1:])


def test_weights_sum_to_one():
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)
