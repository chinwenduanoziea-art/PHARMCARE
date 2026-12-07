
"""
PHARMCARE - Developed by Oladimeji RaphaelGafari
Smart Medicine Search and Generic Substitution

TF-IDF and cosine similarity rank search results.
Exact normalized active-ingredient matching identifies
potential same-ingredient alternatives.

This module does not establish clinical interchangeability.
"""

import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def normalize(value):
    """Normalize text for consistent comparison."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def ingredient_key(value):
    """
    Compare ingredients conservatively.
    Only semicolon-separated ingredient lists are split.
    """
    ingredients = [
        normalize(item)
        for item in str(value or "").split(";")
        if normalize(item)
    ]
    return tuple(sorted(set(ingredients)))


class DrugSearchEngine:
    """Search medicine records and identify potential alternatives."""

    def __init__(self, catalog):
        self.catalog = catalog.copy().fillna("")
        self.columns = {
            normalize(column): column
            for column in self.catalog.columns
        }

        self.name_col = self._column("Product Name")
        self.ingredient_col = self._column("Active Ingredients")

        if not self.name_col or not self.ingredient_col:
            raise ValueError(
                "Catalogue must contain Product Name "
                "and Active Ingredients columns."
            )

        self.text_data = self.catalog.apply(
            lambda row: " ".join(
                normalize(value) for value in row
            ),
            axis=1
        )

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english"
        )

        self.matrix = (
            self.vectorizer.fit_transform(self.text_data)
            if len(self.catalog) else None
        )

    def _column(self, name):
        return self.columns.get(normalize(name))

    def _value(self, row, name):
        column = self._column(name)
        return row[column] if column else ""

    def search(self, query, top_k=10):
        """Return medicine records ranked by text similarity."""
        if not normalize(query) or self.matrix is None:
            return []

        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(
            query_vector, self.matrix
        ).flatten()

        ranked = scores.argsort()[::-1][:top_k]
        results = []

        for index in ranked:
            if scores[index] <= 0:
                continue

            record = self.catalog.iloc[index].to_dict()
            record["similarity_score"] = round(
                float(scores[index]), 4
            )
            results.append(record)

        return results

    def alternatives_for_id(self, catalog_id):
        """
        Find potential alternatives with exactly matching
        normalized active ingredients.

        Both records must be marked VERIFIED.
        """
        if "catalog_id" not in self.catalog.columns:
            raise ValueError(
                "Catalogue needs a catalog_id column "
                "to look up alternatives."
            )

        selected = self.catalog[
            self.catalog["catalog_id"].astype(str)
            == str(catalog_id)
        ]

        if selected.empty:
            return []

        original = selected.iloc[0]

        status_col = self._column("Validation Status")
        if not status_col:
            return []

        if normalize(original[status_col]) != "verified":
            return []

        original_key = ingredient_key(
            original[self.ingredient_col]
        )

        if not original_key:
            return []

        results = []

        for _, candidate in self.catalog.iterrows():
            if str(candidate["catalog_id"]) == str(catalog_id):
                continue

            if normalize(candidate[status_col]) != "verified":
                continue

            if ingredient_key(
                candidate[self.ingredient_col]
            ) != original_key:
                continue

            results.append({
                "catalog_id": candidate["catalog_id"],
                "product_name": candidate[self.name_col],
                "active_ingredients": candidate[self.ingredient_col],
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
                    "Same active ingredients do not establish "
                    "clinical interchangeability."
                )
            })

        return results
