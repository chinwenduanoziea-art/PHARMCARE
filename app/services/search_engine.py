"""
PHARMCARE Smart Medicine Search & Generic Substitution Engine.

Combines TF-IDF cosine similarity ranking with normalized active-ingredient
matching and strength / dosage form / route comparisons.
"""

import os
import re
from typing import Optional, Union
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def normalize(value) -> str:
    """Normalize text for consistent comparison."""
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def ingredient_key(value) -> tuple[str, ...]:
    """
    Create a conservative ingredient comparison key.
    Semicolon-separated ingredients are split and normalized.
    """
    if value is None or pd.isna(value):
        return ()

    ingredients = [
        normalize(item)
        for item in str(value).split(";")
        if normalize(item)
    ]

    return tuple(sorted(set(ingredients)))


class DrugSearchEngine:
    """PHARMCARE medicine search and alternative discovery."""

    def __init__(
        self,
        catalog: Optional[Union[pd.DataFrame, str]] = "data/drug_catalog.csv",
    ):
        if isinstance(catalog, str):
            self.csv_path = catalog
            self.catalog = (
                pd.read_csv(catalog).fillna("") if os.path.exists(catalog) else pd.DataFrame()
            )
        elif isinstance(catalog, pd.DataFrame):
            self.csv_path = "data/drug_catalog.csv"
            self.catalog = catalog.copy().fillna("")
        else:
            self.csv_path = "data/drug_catalog.csv"
            self.catalog = pd.DataFrame()

        self.df = self.catalog
        self.columns = {
            normalize(column): column
            for column in self.catalog.columns
        }

        self.name_col = self._column("Product name") or self._column("brand_name")
        self.ingredient_col = self._column("Active ingredients") or self._column("generic_name")
        self.nrn_col = self._column("NRN")

        if not self.catalog.empty and (not self.name_col or not self.ingredient_col):
            raise ValueError(
                "Catalogue must contain Product name and Active ingredients columns."
            )

        searchable_columns = [
            "Product name",
            "Active ingredients",
            "Product category",
            "Form",
            "ROA",
            "Strengths",
            "brand_name",
            "generic_name",
        ]

        available_columns = [
            self._column(name)
            for name in searchable_columns
            if self._column(name)
        ]

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
        )
        self.matrix = None
        self.tfidf_matrix = None

        if not self.catalog.empty and available_columns:
            self.text_data = self.catalog[available_columns].apply(
                lambda row: " ".join(normalize(value) for value in row),
                axis=1,
            )
            try:
                self.matrix = self.vectorizer.fit_transform(self.text_data)
                self.tfidf_matrix = self.matrix
            except ValueError:
                self.matrix = None
                self.tfidf_matrix = None
        else:
            self.text_data = pd.Series(dtype=str)

    def _column(self, name: str) -> Optional[str]:
        return self.columns.get(normalize(name))

    def _value(self, row, name: str) -> str:
        column = self._column(name)
        return row[column] if column else ""

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Return medicines ranked by TF-IDF cosine similarity."""
        if (
            not normalize(query)
            or self.matrix is None
            or top_k <= 0
        ):
            return []

        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).flatten()
        ranked = scores.argsort()[::-1][:top_k]

        results = []
        for index in ranked:
            if scores[index] <= 0:
                continue

            record = self.catalog.iloc[index].to_dict()
            score_val = round(float(scores[index]), 4)
            record["similarity_score"] = score_val
            record["relevance_score"] = score_val
            results.append(record)

        return results

    def search_drugs(self, query: str, top_n: int = 5) -> list[dict]:
        """Backward-compatible search method using top_n."""
        return self.search(query=query, top_k=top_n)

    def alternatives_for_nrn(self, nrn) -> list[dict]:
        """
        Find potential same-ingredient alternatives.

        Requires a separate Validation Status column marked VERIFIED.
        """
        if not self.nrn_col:
            return []

        validation_col = self._column("Validation Status")
        if not validation_col:
            return []

        selected = self.catalog[
            self.catalog[self.nrn_col].astype(str).str.strip()
            == str(nrn).strip()
        ]

        if selected.empty:
            return []

        original = selected.iloc[0]

        if normalize(original[validation_col]) != "verified":
            return []

        original_key = ingredient_key(original[self.ingredient_col])
        if not original_key:
            return []

        results = []
        for _, candidate in self.catalog.iterrows():
            if str(candidate[self.nrn_col]).strip() == str(nrn).strip():
                continue

            if normalize(candidate[validation_col]) != "verified":
                continue

            candidate_key = ingredient_key(candidate[self.ingredient_col])
            if candidate_key != original_key:
                continue

            results.append({
                "nrn": candidate[self.nrn_col],
                "product_name": candidate[self.name_col],
                "active_ingredients": candidate[self.ingredient_col],
                "strength": self._value(candidate, "Strengths"),
                "form": self._value(candidate, "Form"),
                "route": self._value(candidate, "ROA"),
                "same_strength": (
                    normalize(self._value(original, "Strengths"))
                    == normalize(self._value(candidate, "Strengths"))
                ),
                "same_form": (
                    normalize(self._value(original, "Form"))
                    == normalize(self._value(candidate, "Form"))
                ),
                "same_route": (
                    normalize(self._value(original, "ROA"))
                    == normalize(self._value(candidate, "ROA"))
                ),
                "notice": (
                    "Matching active ingredients alone do not "
                    "establish clinical interchangeability."
                ),
            })

        return results

    def alternatives_for_id(self, nrn) -> list[dict]:
        """Backward-compatible alternative lookup using NRN."""
        return self.alternatives_for_nrn(nrn)
