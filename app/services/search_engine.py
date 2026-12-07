
"""
PHARMCARE Smart Medicine Search
Developed by Oladimeji RaphaelGafari

TF-IDF and cosine similarity rank medicine search results.
Exact normalized active ingredients identify potential
same-ingredient alternatives.

Search similarity does not establish clinical equivalence.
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
    Create a conservative ingredient comparison key.
    Only semicolon-separated ingredients are split.
    """
    if pd.isna(value):
        return ()

    ingredients = [
        normalize(item)
        for item in str(value).split(";")
        if normalize(item)
    ]

    return tuple(sorted(set(ingredients)))


class DrugSearchEngine:
    """PHARMCARE medicine search and alternative discovery."""

    def __init__(self, catalog):
        self.catalog = catalog.copy().fillna("")

        self.columns = {
            normalize(column): column
            for column in self.catalog.columns
        }

        self.name_col = self._column("Product name")
        self.ingredient_col = self._column("Active ingredients")
        self.nrn_col = self._column("NRN")

        if not self.name_col or not self.ingredient_col:
            raise ValueError(
                "Catalogue must contain Product name "
                "and Active ingredients columns."
            )

        searchable_columns = [
            "Product name",
            "Active ingredients",
            "Product category",
            "Form",
            "ROA",
            "Strengths",
        ]

        available_columns = [
            self._column(name)
            for name in searchable_columns
            if self._column(name)
        ]

        self.text_data = self.catalog[available_columns].apply(
            lambda row: " ".join(
                normalize(value) for value in row
            ),
            axis=1
        )

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english"
        )

        self.matrix = None

        if not self.text_data.empty:
            try:
                self.matrix = self.vectorizer.fit_transform(
                    self.text_data
                )
            except ValueError:
                self.matrix = None

    def _column(self, name):
        return self.columns.get(normalize(name))

    def _value(self, row, name):
        column = self._column(name)
        return row[column] if column else ""

    def search(self, query, top_k=10):
        """Return medicines ranked by text similarity."""
        if (
            not normalize(query)
            or self.matrix is None
            or top_k <= 0
        ):
            return []

        query_vector = self.vectorizer.transform([query])

        scores = cosine_similarity(
            query_vector,
            self.matrix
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

    def alternatives_for_nrn(self, nrn):
        """
        Find potential same-ingredient alternatives.

        Requires a separate Validation Status column marked
        VERIFIED. The catalogue's regulatory Status column
        is not treated as independent ingredient verification.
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

        original_key = ingredient_key(
            original[self.ingredient_col]
        )

        if not original_key:
            return []

        results = []

        for _, candidate in self.catalog.iterrows():

            if str(candidate[self.nrn_col]).strip() == str(nrn).strip():
                continue

            if normalize(candidate[validation_col]) != "verified":
                continue

            candidate_key = ingredient_key(
                candidate[self.ingredient_col]
            )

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
                )
            })

        return results

    def alternatives_for_id(self, nrn):
        """Backward-compatible alternative lookup using NRN."""
        return self.alternatives_for_nrn(nrn)
