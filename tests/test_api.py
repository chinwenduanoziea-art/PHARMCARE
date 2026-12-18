from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "PharmCare AI/ML Microservice"


def test_verify_drug_post_endpoint_uses_catalog_snapshot():
    response = client.post(
        "/verify-drug",
        json={
            "nrn": "A4-101983",
            "product_name": "1980 Paracetamol 300 mg/2 mL Injection",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["verification"]["decision"] == "verified"

def test_rank_pharmacies_success():
    payload = {
        "drug_name": "Amoxicillin 500mg",
        "max_budget_ngn": 5000.0,
        "max_distance_km": 10.0,
        "offers": [
            {
                "pharmacy_id": "p1",
                "pharmacy_name": "MediPlus Pharmacy (Lekki)",
                "drug_name": "Amoxicillin 500mg",
                "price_ngn": 4000.0,
                "distance_km": 3.5,
                "vendor_rating": 4.8,
                "in_stock": True
            },
            {
                "pharmacy_id": "p2",
                "pharmacy_name": "HealthGrid Pharmacy (Victoria Island)",
                "drug_name": "Amoxicillin 500gm",
                "price_ngn": 3500.0,
                "distance_km": 8.0,
                "vendor_rating": 4.2,
                "in_stock": True
            }
        ]
    }

    response = client.post("/rank-pharmacies", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["total_matched"] == 2

def test_search_medications():
    response = client.get("/search?q=Amoxicillin&limit=3")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["query"] == "Amoxicillin"
    assert "results" in data
def test_alternatives_endpoint():
    response = client.get("/alternatives", params={"nrn": "04-0001"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "alternatives" in data

def test_verify_drug_endpoint():
    response = client.get("/verify-drug", params={"nrn": "INVALID-NRN"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["verification"]["decision"] == "blocked"

def test_safety_and_market_insights_endpoints():
    safety_resp = client.get("/safety-report")
    assert safety_resp.status_code == 200
    assert "report" in safety_resp.json()

    insights_resp = client.get("/market-insights")
    assert insights_resp.status_code == 200
    insights_data = insights_resp.json()
    assert "insights" in insights_data
    assert "chart_series" in insights_data

def test_rank_pharmacies_weighted_endpoint():
    payload = {
        "drug_name": "Amoxicillin 500mg",
        "max_budget_ngn": 5000,
        "max_distance_km": 10,
        "sort_by": "weighted",
        "offers": [
            {
                "pharmacy_id": "p1",
                "pharmacy_name": "Unverified Cheap Pharmacy",
                "drug_name": "Amoxicillin 500mg",
                "price_ngn": 1800,
                "distance_km": 4.0,
                "vendor_rating": 3.5,
                "in_stock": True,
                "pharmacy_license": "not_verified",
                "catalog_match": False,
                "catalog_registration_status": "Inactive"
            },
            {
                "pharmacy_id": "p2",
                "pharmacy_name": "Verified Trusted Pharmacy",
                "drug_name": "Amoxicillin 500mg",
                "price_ngn": 2000,
                "distance_km": 2.0,
                "vendor_rating": 4.8,
                "in_stock": True,
                "pharmacy_license": "verified",
                "catalog_match": True,
                "catalog_registration_status": "Active"
            }
        ]
    }
    response = client.post("/rank-pharmacies", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["sort_by"] == "weighted"
    assert data["total_matched"] == 2
    assert data["ranked_offers"][0]["pharmacy_id"] == "p2"
    assert "composite_score" in data["ranked_offers"][0]
