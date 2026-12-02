from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

app = FastAPI(
    title="PharmCare AI/ML Microservice",
    description="PCN-Compliant P2P Pharmacy Offer Ranking and Verification API",
    version="1.0.0"
)

class PharmacyOffer(BaseModel):
    pharmacy_id: str
    pharmacy_name: str
    drug_name: str
    price_ngn: float
    distance_km: float
    vendor_rating: float
    in_stock: bool

class RankingRequest(BaseModel):
    drug_name: str
    max_budget_ngn: float
    max_distance_km: float
    offers: List[PharmacyOffer]

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "PharmCare AI/ML Microservice"}

@app.post("/rank-pharmacies")
def rank_pharmacies(payload: RankingRequest):
    valid_offers = [
        offer for offer in payload.offers
        if offer.in_stock 
        and offer.price_ngn <= payload.max_budget_ngn 
        and offer.distance_km <= payload.max_distance_km
    ]

    if not valid_offers:
        raise HTTPException(
            status_code=404, 
            detail="No accredited pharmacies found matching your budget, distance, and stock criteria."
        )

    max_price = max(o.price_ngn for o in valid_offers) if valid_offers else 1
    max_dist = max(o.distance_km for o in valid_offers) if valid_offers else 1

    scored_offers = []
    for offer in valid_offers:
        price_score = 1 - (offer.price_ngn / max_price) if max_price > 0 else 1
        distance_score = 1 - (offer.distance_km / max_dist) if max_dist > 0 else 1
        rating_score = offer.vendor_rating / 5.0

        composite_score = (0.4 * price_score) + (0.3 * distance_score) + (0.3 * rating_score)

        scored_offers.append({
            "pharmacy_id": offer.pharmacy_id,
            "pharmacy_name": offer.pharmacy_name,
            "drug_name": offer.drug_name,
            "price_ngn": offer.price_ngn,
            "distance_km": offer.distance_km,
            "vendor_rating": offer.vendor_rating,
            "match_score": round(composite_score, 4)
        })

    ranked_results = sorted(scored_offers, key=lambda x: x["match_score"], reverse=True)

    return {
        "status": "success",
        "drug_requested": payload.drug_name,
        "total_matched": len(ranked_results),
        "recommended_pharmacies": ranked_results
    }