from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "PharmCare AI/ML Microservice"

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