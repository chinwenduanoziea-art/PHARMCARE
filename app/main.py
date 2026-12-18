from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional, Literal
import pandas as pd
import os

from app.services.search_engine import DrugSearchEngine
from app.services.safety_guardrails import verify_drug, build_safety_report
from app.services.trust_scoring import rank_by_weighted_score
from app.market_insights import build_market_insights, to_chart_series

app = FastAPI(
    title="PharmCare API",
    description="Backend API for intelligent medication search, generic substitution, NAFDAC safety verification, market insights, and pharmacy ranking.",
    version="1.0.0"
)

DATA_DIR = "data"
CATALOG_PATH = os.path.join(DATA_DIR, "drug_catalog.csv")
SURVEY_PATH = os.path.join(DATA_DIR, "survey_responses.csv")

search_engine = DrugSearchEngine(CATALOG_PATH)

def load_drug_catalog():
    if not os.path.exists(CATALOG_PATH):
        raise HTTPException(status_code=500, detail="Drug catalog dataset not found.")
    return pd.read_csv(CATALOG_PATH)

def load_survey_responses():
    if not os.path.exists(SURVEY_PATH):
        raise HTTPException(status_code=500, detail="Survey dataset not found.")
    return pd.read_csv(SURVEY_PATH)

@app.get("/")
def read_root():
    return {
        "status": "online",
        "project": "PharmCare API",
        "message": "Welcome to the PharmCare backend. Ready for team service integration."
    }

@app.get("/api/health")
@app.get("/health")
def health_check():
    drugs_df = load_drug_catalog()
    survey_df = load_survey_responses()
    return {
        "status": "healthy",
        "service": "PharmCare AI/ML Microservice",
        "database_status": "connected",
        "drug_catalog_records": len(drugs_df),
        "survey_responses_count": len(survey_df)
    }

@app.get("/search")
def search_medications(q: str = Query(..., description="Medication name or active ingredient to search for"), limit: int = 5):
    """TF-IDF intelligent medication search endpoint."""
    matches = search_engine.search_drugs(q, top_n=limit)
    return {
        "status": "success",
        "query": q,
        "total_results": len(matches),
        "results": matches
    }

@app.get("/alternatives")
@app.get("/substitutes")
def get_medication_alternatives(nrn: str = Query(..., description="NAFDAC Registration Number (NRN) of the reference medicine")):
    """Find potential same-ingredient generic alternatives with strength, form, and route comparisons."""
    alternatives = search_engine.alternatives_for_nrn(nrn)
    return {
        "status": "success",
        "nrn": nrn,
        "total_alternatives": len(alternatives),
        "alternatives": alternatives
    }

@app.get("/verify-drug")
def verify_medication_nrn(
    nrn: str = Query(..., description="NAFDAC Registration Number (NRN) to verify"),
    product_name: Optional[str] = Query(None, description="Optional product name to cross-check against the NRN"),
):
    """Verify a medication's NAFDAC Registration Number (NRN) and active status against the catalog."""
    if not os.path.exists(CATALOG_PATH):
        raise HTTPException(status_code=500, detail="Drug catalog dataset not found.")
    result = verify_drug(CATALOG_PATH, nrn=nrn, product_name=product_name)
    return {
        "status": "success",
        "verification": result
    }

class DrugVerificationRequest(BaseModel):
    nrn: str
    product_name: Optional[str] = None

@app.post("/verify-drug")
def verify_medication_nrn_post(payload: DrugVerificationRequest):
    """JSON-body variant used by the PharmCare application backend."""
    return verify_medication_nrn(payload.nrn, payload.product_name)

@app.get("/safety-report")
def get_safety_report():
    """Return the NAFDAC catalog audit and survey safety-priority report."""
    if not os.path.exists(CATALOG_PATH) or not os.path.exists(SURVEY_PATH):
        raise HTTPException(status_code=500, detail="Required dataset files not found.")
    report = build_safety_report(CATALOG_PATH, SURVEY_PATH)
    return {
        "status": "success",
        "report": report
    }

@app.get("/market-insights")
def get_market_insights():
    """Return price disparity and stock shortage findings plus presentation chart series."""
    if not os.path.exists(SURVEY_PATH):
        raise HTTPException(status_code=500, detail="Survey dataset not found.")
    insights = build_market_insights(SURVEY_PATH)
    return {
        "status": "success",
        "insights": insights,
        "chart_series": to_chart_series(insights)
    }

class PharmacyOffer(BaseModel):
    pharmacy_id: str
    pharmacy_name: str
    drug_name: str
    price_ngn: float
    distance_km: float
    vendor_rating: float
    in_stock: bool
    pharmacy_license: Optional[str] = "unknown"
    medicine_registration: Optional[str] = "unknown"
    catalog_match: Optional[bool] = None
    catalog_registration_status: Optional[str] = None

class RankRequest(BaseModel):
    drug_name: str
    max_budget_ngn: float
    max_distance_km: float
    offers: List[PharmacyOffer]
    sort_by: Literal["default", "weighted"] = "default"

@app.post("/rank-pharmacies")
def rank_pharmacies(payload: RankRequest):
    valid_offers = [
        offer for offer in payload.offers
        if offer.in_stock 
        and offer.price_ngn <= payload.max_budget_ngn 
        and offer.distance_km <= payload.max_distance_km
    ]
    
    offer_dicts = [offer.model_dump() for offer in valid_offers]
    scored_offers = rank_by_weighted_score(offer_dicts)

    if payload.sort_by == "weighted":
        ranked_offers = scored_offers
    else:
        ranked_offers = sorted(
            scored_offers,
            key=lambda x: (x["price_ngn"], x["distance_km"], -x["vendor_rating"])
        )
    
    return {
        "status": "success",
        "drug_name": payload.drug_name,
        "sort_by": payload.sort_by,
        "total_matched": len(ranked_offers),
        "ranked_offers": ranked_offers
    }
