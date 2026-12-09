"""Drug verification and survey-informed safety guardrails.

The catalog bundled with this project is a point-in-time data source.  A
positive result from this module means that a submitted drug matches an active
record in that catalog; it is not a live response from NAFDAC.

The public entry points intentionally return dictionaries so they can be used
directly by the FastAPI layer without introducing another serialization
dependency.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

VERIFIED = "verified"
REVIEW = "review"
BLOCKED = "blocked"

ACTIVE = "Active"
ONGOING_RENEWAL = "Ongoing Renewal"
UNKNOWN_STATUS = "Unknown"

_STATUS_ALIASES = {
    "active": ACTIVE,
    "ongoing renewal": ONGOING_RENEWAL,
    "renewal ongoing": ONGOING_RENEWAL,
    "under renewal": ONGOING_RENEWAL,
}

_NRN_PREFIX = re.compile(
    r"^(?:NAFDAC\s+)?(?:REG(?:ISTRATION)?\.?\s*(?:NO|NUMBER)\.?|NRN)\s*[:#-]?\s*",
    flags=re.IGNORECASE,
)
_VALID_NRN = re.compile(r"^[A-Z0-9]+(?:[-/][A-Z0-9]+)+$")

_FEATURE_COLUMN_HINTS = ("features", "valuable")
_CONCERN_COLUMN_HINTS = ("concerns", "purchasing", "online")
_IMPROVEMENT_COLUMN_HINTS = ("improvements", "easier", "safer")

# Keyword coding is deliberately explicit and inspectable.  A response can be
# counted in more than one theme, so theme totals need not equal respondent
# totals.
_SAFETY_THEMES = {
    "counterfeit_or_authenticity": re.compile(
        r"\b(fake|counterfeit|authentic\w*|original\w*|genu\w*|"
        r"legitimate|scam|validity|nafdac|verification codes?)\b",
        flags=re.IGNORECASE,
    ),
    "expiration_storage_or_handling": re.compile(
        r"\b(expir\w*|stor\w*|temperature\w*|handling|transit|unsafe)\b",
        flags=re.IGNORECASE,
    ),
    "wrong_drug_dose_or_prescription": re.compile(
        r"\b(wrong|incorrect|mix[ -]?up|dosage|dose|strength|prescription|"
        r"proscription|prescrib\w*|dispens\w*)\b",
        flags=re.IGNORECASE,
    ),
    "licensed_professional_or_advice": re.compile(
        r"\b(licen[cs]\w*|qualified|doctor|pharmacist|professional|personnel|"
        r"consult\w*|physician)\b",
        flags=re.IGNORECASE,
    ),
    "privacy_or_data_misuse": re.compile(
        r"\b(privacy|confidential\w*|medical (?:information|records?)|"
        r"personal information|misuse|shared without)\b",
        flags=re.IGNORECASE,
    ),
    "delivery_or_packaging": re.compile(
        r"\b(deliver\w*|package|packaging|distribution|transit)\b",
        flags=re.IGNORECASE,
    ),
    "affordability_or_fees": re.compile(
        r"\b(price|prices|cost|costs|fee|fees|afford\w*)\b",
        flags=re.IGNORECASE,
    ),
    "availability_or_access": re.compile(
        r"\b(availab\w*|access|nearby|close by|locate|opening)\b",
        flags=re.IGNORECASE,
    ),
}

_NO_CONCERN = re.compile(
    r"^\s*(?:none|no concerns?|no complain|i don'?t have any concerns?|"
    r"no idea|not sure|good|it'?s good)\s*[.!]*\s*$",
    flags=re.IGNORECASE,
)


def _clean_text(value: Any) -> str:
    """Return a Unicode-normalized, whitespace-collapsed string."""

    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    return " ".join(text.strip().split())


def normalize_nrn(value: Any) -> str:
    """Canonicalize an NRN while retaining legacy slash-based identifiers."""

    nrn = _clean_text(value).upper()
    nrn = nrn.replace("–", "-").replace("—", "-")
    nrn = _NRN_PREFIX.sub("", nrn)
    return re.sub(r"\s*([/-])\s*|\s+", lambda match: match.group(1) or "", nrn)


def is_valid_nrn(value: Any) -> bool:
    """Check the structural shape of an NRN without assuming a letter prefix."""

    return bool(_VALID_NRN.fullmatch(normalize_nrn(value)))


def normalize_status(value: Any) -> str:
    """Map known catalog statuses to stable labels and everything else to Unknown."""

    return _STATUS_ALIASES.get(_clean_text(value).casefold(), UNKNOWN_STATUS)


def load_csv(path: str | Path) -> list[dict[str, str]]:
    """Load a UTF-8 CSV as row dictionaries."""

    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def clean_catalog(
    records: Iterable[Mapping[str, Any]],
    *,
    preserve_raw: bool = True,
) -> list[dict[str, Any]]:
    """Return catalog rows with canonical ``NRN`` and ``Status`` values.

    The input is never modified.  Raw values are preserved in ``NRN_raw`` and
    ``Status_raw`` by default to make later verification decisions auditable.
    """

    cleaned: list[dict[str, Any]] = []
    for record in records:
        row = dict(record)
        raw_nrn = row.get("NRN", "")
        raw_status = row.get("Status", "")
        if preserve_raw:
            row["NRN_raw"] = raw_nrn
            row["Status_raw"] = raw_status
        row["NRN"] = normalize_nrn(raw_nrn)
        row["Status"] = normalize_status(raw_status)
        cleaned.append(row)
    return cleaned


def load_and_clean_catalog(path: str | Path) -> list[dict[str, Any]]:
    """Load and normalize a drug catalog CSV."""

    return clean_catalog(load_csv(path))


def write_clean_catalog(
    input_path: str | Path,
    output_path: str | Path,
    *,
    preserve_raw: bool = True,
) -> Path:
    """Write a normalized copy of the catalog, leaving the source untouched."""

    rows = clean_catalog(load_csv(input_path), preserve_raw=preserve_raw)
    if not rows:
        raise ValueError("Cannot write an empty catalog")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return destination


def _normalise_product_name(value: Any) -> str:
    text = _clean_text(value).casefold()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _catalog_index(
    catalog: Iterable[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw_record in catalog:
        record = dict(raw_record)
        record["NRN"] = normalize_nrn(record.get("NRN", ""))
        record["Status"] = normalize_status(record.get("Status", ""))
        if record["NRN"]:
            index[record["NRN"]].append(record)
    return dict(index)


def _public_match(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return only evidence useful to API consumers."""

    fields = (
        "Product Name",
        "Active Ingredients",
        "Product Category",
        "NRN",
        "Form",
        "Strengths",
        "Applicant Name",
        "Approval Date",
        "Status",
    )
    return {field: record.get(field, "") for field in fields}


def verify_drug(
    catalog: Iterable[Mapping[str, Any]] | str | Path,
    nrn: Any,
    product_name: Any | None = None,
) -> dict[str, Any]:
    """Verify a submitted NRN and optional product name against the catalog.

    ``verified`` requires one matching record with an ``Active`` status.
    Renewal, unknown-status, and duplicate records are routed to ``review``;
    missing, malformed, unknown, or name-mismatched identifiers are blocked.
    """

    records = load_and_clean_catalog(catalog) if isinstance(catalog, (str, Path)) else clean_catalog(catalog)
    submitted_nrn = normalize_nrn(nrn)
    base: dict[str, Any] = {
        "decision": BLOCKED,
        "is_verified": False,
        "submitted_nrn": submitted_nrn,
        "submitted_product_name": _clean_text(product_name),
        "reasons": [],
        "match": None,
    }

    if not submitted_nrn:
        base["reasons"] = ["NRN is required"]
        return base
    if not is_valid_nrn(submitted_nrn):
        base["reasons"] = ["NRN has an invalid format"]
        return base

    matches = _catalog_index(records).get(submitted_nrn, [])
    if not matches:
        base["reasons"] = ["NRN was not found in the catalog snapshot"]
        return base

    if product_name:
        expected = _normalise_product_name(product_name)
        named_matches = [
            record
            for record in matches
            if _normalise_product_name(record.get("Product Name", "")) == expected
        ]
        if not named_matches:
            base["reasons"] = ["NRN exists but does not match the submitted product name"]
            base["match"] = _public_match(matches[0]) if len(matches) == 1 else None
            return base
        matches = named_matches

    if len(matches) > 1:
        base["decision"] = REVIEW
        base["reasons"] = ["Multiple catalog records share this NRN"]
        base["matches"] = [_public_match(record) for record in matches]
        return base

    match = matches[0]
    base["match"] = _public_match(match)
    if match["Status"] == ACTIVE:
        base["decision"] = VERIFIED
        base["is_verified"] = True
        base["reasons"] = ["NRN matches one active catalog record"]
    elif match["Status"] == ONGOING_RENEWAL:
        base["decision"] = REVIEW
        base["reasons"] = ["Registration is undergoing renewal"]
    else:
        base["decision"] = REVIEW
        base["reasons"] = ["Catalog status is unknown and requires manual review"]
    return base


def filter_unsafe_products(
    products: Iterable[Mapping[str, Any]],
    catalog: Iterable[Mapping[str, Any]] | str | Path,
    *,
    nrn_field: str = "nrn",
    product_name_field: str = "product_name",
) -> dict[str, Any]:
    """Partition products into verified, review, and blocked collections."""

    catalog_records = (
        load_and_clean_catalog(catalog)
        if isinstance(catalog, (str, Path))
        else clean_catalog(catalog)
    )
    partitions: dict[str, list[dict[str, Any]]] = {
        VERIFIED: [],
        REVIEW: [],
        BLOCKED: [],
    }
    for product in products:
        item = dict(product)
        result = verify_drug(
            catalog_records,
            item.get(nrn_field),
            item.get(product_name_field),
        )
        partitions[result["decision"]].append(
            {"product": item, "verification": result}
        )

    return {
        "total": sum(len(items) for items in partitions.values()),
        "counts": {decision: len(items) for decision, items in partitions.items()},
        **partitions,
    }


def _find_column(columns: Iterable[str], required_terms: Sequence[str]) -> str:
    for column in columns:
        lowered = _clean_text(column).casefold()
        if all(term.casefold() in lowered for term in required_terms):
            return column
    raise KeyError(
        f"No survey column contains all terms {list(required_terms)!r}. "
        f"Available columns: {list(columns)!r}"
    )


def _split_multiselect(value: Any) -> list[str]:
    text = _clean_text(value)
    if not text:
        return []
    # Survey choices end in a period and are exported as "choice., choice.".
    parts = re.split(r"(?<=\.)\s*,\s*", text)
    return [_clean_text(part).rstrip(".") for part in parts if _clean_text(part)]


def _percentage(count: int, denominator: int) -> float:
    return round((count / denominator * 100) if denominator else 0.0, 1)


def _feature_summary(records: Sequence[Mapping[str, Any]], column: str) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    answered = 0
    for record in records:
        options = _split_multiselect(record.get(column, ""))
        if options:
            answered += 1
            counts.update(set(options))
    return {
        "question": "Q8",
        "column": column,
        "n_respondents": len(records),
        "n_answered": answered,
        "requested_safeguards": [
            {
                "label": label,
                "count": count,
                "pct_respondents": _percentage(count, len(records)),
            }
            for label, count in counts.most_common()
        ],
    }


def _theme_summary(
    records: Sequence[Mapping[str, Any]],
    column: str,
    question: str,
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    answered = 0
    no_concern = 0
    other = 0
    for record in records:
        answer = _clean_text(record.get(column, ""))
        if not answer:
            continue
        answered += 1
        if _NO_CONCERN.fullmatch(answer):
            no_concern += 1
            continue
        matched = [name for name, pattern in _SAFETY_THEMES.items() if pattern.search(answer)]
        if matched:
            counts.update(matched)
        else:
            other += 1

    return {
        "question": question,
        "column": column,
        "n_respondents": len(records),
        "n_answered": answered,
        "themes_overlap": True,
        "themes": [
            {
                "theme": theme,
                "count": count,
                "pct_respondents": _percentage(count, len(records)),
            }
            for theme, count in counts.most_common()
        ],
        "no_concern_count": no_concern,
        "other_count": other,
    }


def summarize_safety_concerns(
    survey: Iterable[Mapping[str, Any]] | str | Path,
) -> dict[str, Any]:
    """Summarize Q8 safeguards, Q9 concerns, and Q10 improvements."""

    records = load_csv(survey) if isinstance(survey, (str, Path)) else [dict(row) for row in survey]
    if not records:
        raise ValueError("Survey contains no responses")
    columns = records[0].keys()
    feature_column = _find_column(columns, _FEATURE_COLUMN_HINTS)
    concern_column = _find_column(columns, _CONCERN_COLUMN_HINTS)
    improvement_column = _find_column(columns, _IMPROVEMENT_COLUMN_HINTS)
    return {
        "respondents": len(records),
        "q8_requested_safeguards": _feature_summary(records, feature_column),
        "q9_safety_concerns": _theme_summary(records, concern_column, "Q9"),
        "q10_requested_improvements": _theme_summary(
            records, improvement_column, "Q10"
        ),
    }


def _catalog_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    statuses = Counter(record.get("Status", UNKNOWN_STATUS) for record in records)
    nrns = [normalize_nrn(record.get("NRN", "")) for record in records]
    duplicate_count = sum(count - 1 for count in Counter(nrns).values() if count > 1)
    return {
        "total_records": len(records),
        "status_counts": dict(statuses),
        "blank_nrn_count": sum(not nrn for nrn in nrns),
        "invalid_nrn_count": sum(bool(nrn) and not is_valid_nrn(nrn) for nrn in nrns),
        "duplicate_nrn_record_count": duplicate_count,
    }


def build_safety_report(
    catalog_path: str | Path,
    survey_path: str | Path,
) -> dict[str, Any]:
    """Build the catalog audit plus the Q8-Q10 safety-priority report."""

    catalog = load_and_clean_catalog(catalog_path)
    return {
        "catalog_source": str(catalog_path),
        "survey_source": str(survey_path),
        "catalog_summary": _catalog_summary(catalog),
        "survey_summary": summarize_safety_concerns(survey_path),
        "guardrail_policy": {
            VERIFIED: "One active catalog record with a matching NRN and product name",
            REVIEW: "Renewal, unknown status, or duplicate records require manual review",
            BLOCKED: "Missing, malformed, unknown, or product-mismatched NRNs are rejected",
        },
        "limitations": [
            "The catalog is a point-in-time snapshot, not a live NAFDAC lookup.",
            "Approval Date is not an expiry date.",
            "Survey theme coding is keyword-based and themes can overlap.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, help="Path to drug_catalog.csv")
    parser.add_argument("survey", type=Path, help="Path to survey_responses.csv")
    args = parser.parse_args(argv)
    print(json.dumps(build_safety_report(args.catalog, args.survey), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
