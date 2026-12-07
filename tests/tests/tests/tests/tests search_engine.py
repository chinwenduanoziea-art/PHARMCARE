
import pandas as pd
import pytest

from app.services.search_engine import DrugSearchEngine


@pytest.fixture
def sample_catalog():
    return pd.DataFrame([
        {
            "catalog_id": "001",
            "Product Name": "Paracetamol Brand A",
            "Active Ingredients": "Paracetamol",
            "Strengths": "500mg",
            "Form": "Tablet",
            "ROA": "Oral",
            "Validation Status": "VERIFIED",
        },
        {
            "catalog_id": "002",
            "Product Name": "Paracetamol Brand B",
            "Active Ingredients": "Paracetamol",
            "Strengths": "500mg",
            "Form": "Tablet",
            "ROA": "Oral",
            "Validation Status": "VERIFIED",
        },
        {
            "catalog_id": "003",
            "Product Name": "Paracetamol Syrup",
            "Active Ingredients": "Paracetamol",
            "Strengths": "120mg/5ml",
            "Form": "Syrup",
            "ROA": "Oral",
            "Validation Status": "VERIFIED",
        },
        {
            "catalog_id": "004",
            "Product Name": "Ibuprofen Brand C",
            "Active Ingredients": "Ibuprofen",
            "Strengths": "400mg",
            "Form": "Tablet",
            "ROA": "Oral",
            "Validation Status": "VERIFIED",
        },
        {
            "catalog_id": "005",
            "Product Name": "Paracetamol Brand D",
            "Active Ingredients": "Paracetamol",
            "Strengths": "500mg",
            "Form": "Tablet",
            "ROA": "Oral",
            "Validation Status": "UNVERIFIED",
        },
    ])


def test_search_returns_results(sample_catalog):
    engine = DrugSearchEngine(sample_catalog)

    results = engine.search("Paracetamol tablet")

    assert len(results) > 0
    assert "similarity_score" in results[0]


def test_search_respects_top_k(sample_catalog):
    engine = DrugSearchEngine(sample_catalog)

    results = engine.search("Paracetamol", top_k=2)

    assert len(results) <= 2


def test_same_ingredient_alternatives(sample_catalog):
    engine = DrugSearchEngine(sample_catalog)

    results = engine.alternatives_for_id("001")

    names = [item["product_name"] for item in results]

    assert "Paracetamol Brand B" in names
    assert "Ibuprofen Brand C" not in names


def test_strength_and_form_are_reported(sample_catalog):
    engine = DrugSearchEngine(sample_catalog)

    results = engine.alternatives_for_id("001")

    syrup = next(
        item for item in results
        if item["product_name"] == "Paracetamol Syrup"
    )

    assert syrup["same_strength"] is False
    assert syrup["same_form"] is False


def test_unverified_products_are_excluded(sample_catalog):
    engine = DrugSearchEngine(sample_catalog)

    results = engine.alternatives_for_id("001")

    names = [item["product_name"] for item in results]

    assert "Paracetamol Brand D" not in names


def test_unknown_catalog_id_returns_empty(sample_catalog):
    engine = DrugSearchEngine(sample_catalog)

    assert engine.alternatives_for_id("999") == []


def test_empty_search_returns_empty(sample_catalog):
    engine = DrugSearchEngine(sample_catalog)

    assert engine.search("") == []


def test_missing_required_column_raises_error():
    catalog = pd.DataFrame({
        "Product Name": ["Example"]
    })

    with pytest.raises(ValueError):
        DrugSearchEngine(catalog)
