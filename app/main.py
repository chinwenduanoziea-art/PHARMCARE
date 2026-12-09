from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import List
import pandas as pd
import os

from app.services.search_engine import DrugSearchEngine

app = FastAPI(
    title="PharmCare API",
    description="Backend API for intelligent medication search, generic substitution, price comparison, and safety verification.",
    version="1.0.0"
)

DATA_DIR = "data"
search_engine = DrugSearchEngine(os.path.join(DATA_DIR, "drug_catalog.csv"))

def load_drug_catalog():
    path = os.path.join(DATA_DIR, "drug_catalog.csv")
    if not os.path.exists(path):
        raise HTTPException(status_code=500, detail="Drug catalog dataset not found.")
    return pd.read_csv(path)

def load_survey_responses():
    path = os.path.join(DATA_DIR, "survey_responses.csv")
    if not os.path.exists(path):
        raise HTTPException(status_code=500, detail="Survey dataset not found.")
    return pd.read_csv(path)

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

class PharmacyOffer(BaseModel):
    pharmacy_id: str
    pharmacy_name: str
    drug_name: str
    price_ngn: float
    distance_km: float
    vendor_rating: float
    in_stock: bool

class RankRequest(BaseModel):
    drug_name: str
    max_budget_ngn: float
    max_distance_km: float
    offers: List[PharmacyOffer]

@app.post("/rank-pharmacies")
def rank_pharmacies(payload: RankRequest):
    valid_offers = [
        offer for offer in payload.offers
        if offer.in_stock 
        and offer.price_ngn <= payload.max_budget_ngn 
        and offer.distance_km <= payload.max_distance_km
    ]
    
    sorted_offers = sorted(
        valid_offers,
        key=lambda x: (x.price_ngn, x.distance_km, -x.vendor_rating)
    )
    
    return {
        "status": "success",
        "drug_name": payload.drug_name,
        "total_matched": len(sorted_offers),
        "ranked_offers": sorted_offers
    }
