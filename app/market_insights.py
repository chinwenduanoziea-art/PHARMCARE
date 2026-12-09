"""Market insights service for the Pharmcare platform.

Derives the two headline market findings from the raw survey export
(``survey_responses.csv``):

* **Price disparities** - the share of respondents who have seen the same
  medication sold at significantly different prices by different pharmacies
  (survey Q5). Headline: **90.9%**.
* **Stock shortages** - the share of respondents who struggle to find a
  specific medication at least *sometimes* (survey Q4). Headline: **57.6%**.

The module is deliberately dependency-light: it uses pandas when it is
available and falls back to the standard-library ``csv`` module otherwise, so
it can run inside the app's service layer or a bare CI container.

Typical use::

    from app.services.market_insights import build_market_insights

    insights = build_market_insights("survey_responses.csv")
    insights["headline"]["price_disparity_pct"]   # 90.9
    insights["headline"]["stock_shortage_pct"]    # 57.6

Run as a script to print the full JSON report::

    python -m app.services.market_insights survey_responses.csv
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, Iterable, List, Mapping, Sequence

__all__ = [
    "PRICE_DISPARITY_ANSWERS",
    "STOCK_SHORTAGE_ANSWERS",
    "load_survey",
    "compute_price_disparity",
    "compute_stock_shortage",
    "build_market_insights",
    "to_chart_series",
]

# --------------------------------------------------------------------------
# Answer sets that count as "affected" (normalised: lower-case, no trailing
# punctuation). Anything else - "No", "Rarely", "Never", "Have never compared
# prices" - is treated as not affected.
# --------------------------------------------------------------------------
PRICE_DISPARITY_ANSWERS = ("yes, frequently", "yes, occasionally")
STOCK_SHORTAGE_ANSWERS = ("sometimes", "often", "very often")

# Column hints: (question prefix, keywords). The survey export may label the
# column either "Q5 Price differences" or with the full question text, so we
# match on the prefix plus a keyword rather than an exact header.
_PRICE_COLUMN_HINT = ("q5", ("price", "different"))
_STOCK_COLUMN_HINT = ("q4", ("struggle", "find"))


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_survey(path: str) -> List[Dict[str, str]]:
    """Load the survey CSV and return it as a list of row dictionaries.

    Uses pandas when importable, otherwise the standard-library ``csv``
    reader. Values are kept as strings so the answer normalisation below is
    the single place that decides what an answer means.
    """
    try:
        import pandas as pd  # type: ignore

        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        return frame.to_dict(orient="records")
    except ImportError:
        import csv

        with open(path, newline="", encoding="utf-8-sig") as handle:
            return [dict(row) for row in csv.DictReader(handle)]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _normalise(value: Any) -> str:
    """Lower-case, strip whitespace and trailing punctuation from an answer."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    return text.rstrip(" .;:")


def _find_column(columns: Iterable[str], prefix: str, keywords: Sequence[str]) -> str:
    """Locate the survey column for a question.

    Prefers a header that starts with the question prefix *and* contains one
    of the keywords; falls back to any header containing all the keywords.
    """
    columns = list(columns)
    prefix = prefix.lower()
    for column in columns:
        lowered = column.strip().lower()
        if lowered.startswith(prefix) and any(k in lowered for k in keywords):
            return column
    for column in columns:
        lowered = column.strip().lower()
        if all(k in lowered for k in keywords):
            return column
    raise KeyError(
        f"No column found for question {prefix!r} (keywords={list(keywords)}). "
        f"Available columns: {columns}"
    )


def _distribution(records: Iterable[Mapping[str, Any]], column: str) -> Dict[str, int]:
    """Count answers in ``column``, skipping blanks."""
    counts: Dict[str, int] = {}
    for row in records:
        answer = _normalise(row.get(column, ""))
        if not answer:
            continue
        counts[answer] = counts.get(answer, 0) + 1
    return counts


def _summarise(
    records: Iterable[Mapping[str, Any]],
    column: str,
    affected_answers: Sequence[str],
    question: str,
    metric: str,
) -> Dict[str, Any]:
    """Build the metric payload shared by both findings."""
    distribution = _distribution(records, column)
    total = sum(distribution.values())
    affected = sum(count for answer, count in distribution.items()
                   if answer in affected_answers)
    rate = affected / total if total else 0.0
    return {
        "question": question,
        "metric": metric,
        "column": column,
        "n": total,
        "affected": affected,
        "rate": round(rate, 4),
        "rate_pct": round(rate * 100, 1),
        "distribution": distribution,
    }


# --------------------------------------------------------------------------
# Public metrics
# --------------------------------------------------------------------------
def compute_price_disparity(
    records: Iterable[Mapping[str, Any]],
    column: str | None = None,
) -> Dict[str, Any]:
    """Share of respondents who have seen significant price differences (Q5)."""
    records = list(records)
    if column is None:
        column = _find_column(records[0].keys(), *_PRICE_COLUMN_HINT)
    return _summarise(
        records, column, PRICE_DISPARITY_ANSWERS,
        question="Q5", metric="price_disparity_rate",
    )


def compute_stock_shortage(
    records: Iterable[Mapping[str, Any]],
    column: str | None = None,
) -> Dict[str, Any]:
    """Share of respondents who struggle to find a medication (Q4)."""
    records = list(records)
    if column is None:
        column = _find_column(records[0].keys(), *_STOCK_COLUMN_HINT)
    return _summarise(
        records, column, STOCK_SHORTAGE_ANSWERS,
        question="Q4", metric="stock_shortage_rate",
    )


def build_market_insights(path: str) -> Dict[str, Any]:
    """Load the survey and return both findings plus the headline figures."""
    records = load_survey(path)
    price = compute_price_disparity(records)
    stock = compute_stock_shortage(records)
    return {
        "source": path,
        "respondents": len(records),
        "price_disparities": price,
        "stock_shortages": stock,
        "headline": {
            "price_disparity_pct": price["rate_pct"],
            "stock_shortage_pct": stock["rate_pct"],
        },
    }


# --------------------------------------------------------------------------
# Chart series (single source of truth for the presentation charts)
# --------------------------------------------------------------------------
def to_chart_series(insights: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the label/count/percentage series the two charts are drawn from.

    Keeps the presentation charts and the service in step: both read the same
    numbers, so a re-run of the survey updates the charts and the API together.
    """
    def _series(metric: Mapping[str, Any]) -> List[Dict[str, Any]]:
        total = metric["n"] or 1
        return [
            {
                "label": answer,
                "count": count,
                "pct": round(count / total * 100, 1),
            }
            for answer, count in sorted(
                metric["distribution"].items(),
                key=lambda item: item[1],
                reverse=True,
            )
        ]

    return {
        "price_disparities": {
            "headline_pct": insights["price_disparities"]["rate_pct"],
            "series": _series(insights["price_disparities"]),
        },
        "stock_shortages": {
            "headline_pct": insights["stock_shortages"]["rate_pct"],
            "series": _series(insights["stock_shortages"]),
        },
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    path = argv[0] if argv else "survey_responses.csv"
    insights = build_market_insights(path)
    print(json.dumps(insights, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
