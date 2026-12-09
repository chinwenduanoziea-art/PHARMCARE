import unittest
from pathlib import Path

from app.services.safety_guardrails import (
    BLOCKED,
    REVIEW,
    VERIFIED,
    build_safety_report,
    filter_unsafe_products,
    is_valid_nrn,
    load_and_clean_catalog,
    normalize_nrn,
    summarize_safety_concerns,
    verify_drug,
)


ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "data" / "drug_catalog.csv"
SURVEY_PATH = ROOT / "data" / "survey_responses.csv"


class SafetyGuardrailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_and_clean_catalog(CATALOG_PATH)

    def test_catalog_is_cleaned_without_rejecting_legacy_nrn(self):
        self.assertEqual(len(self.catalog), 783)
        self.assertEqual(normalize_nrn(" NAFDAC Reg No: a4 - 101983 "), "A4-101983")
        self.assertTrue(is_valid_nrn("4/1/9086"))
        self.assertTrue(all(row["NRN"] for row in self.catalog))

    def test_active_record_is_verified(self):
        result = verify_drug(
            self.catalog,
            "  a4-101983 ",
            "1980 Paracetamol 300 mg/2 mL Injection",
        )
        self.assertEqual(result["decision"], VERIFIED)
        self.assertTrue(result["is_verified"])

    def test_renewal_record_requires_review(self):
        result = verify_drug(self.catalog, "A4-6251", "ASAQ GPSC Tablets")
        self.assertEqual(result["decision"], REVIEW)
        self.assertFalse(result["is_verified"])

    def test_unknown_and_name_mismatch_are_blocked(self):
        unknown = verify_drug(self.catalog, "A0-NOTREAL")
        mismatch = verify_drug(self.catalog, "A4-101983", "Different medicine")
        self.assertEqual(unknown["decision"], BLOCKED)
        self.assertEqual(mismatch["decision"], BLOCKED)

    def test_filter_partitions_products_by_decision(self):
        products = [
            {
                "nrn": "A4-101983",
                "product_name": "1980 Paracetamol 300 mg/2 mL Injection",
            },
            {"nrn": "A4-6251", "product_name": "ASAQ GPSC Tablets"},
            {"nrn": "A0-NOTREAL", "product_name": "Unknown"},
        ]
        result = filter_unsafe_products(products, self.catalog)
        self.assertEqual(result["total"], 3)
        self.assertEqual(result["counts"], {VERIFIED: 1, REVIEW: 1, BLOCKED: 1})

    def test_q8_to_q10_summary_matches_survey(self):
        summary = summarize_safety_concerns(SURVEY_PATH)
        self.assertEqual(summary["respondents"], 66)
        safeguards = summary["q8_requested_safeguards"]["requested_safeguards"]
        self.assertEqual(safeguards[0]["label"], "See nearby verified pharmacies")
        self.assertEqual(safeguards[0]["count"], 44)
        concern_themes = {
            item["theme"]: item["count"]
            for item in summary["q9_safety_concerns"]["themes"]
        }
        self.assertEqual(concern_themes["counterfeit_or_authenticity"], 30)

    def test_full_report_documents_policy_and_catalog_counts(self):
        report = build_safety_report(CATALOG_PATH, SURVEY_PATH)
        self.assertEqual(report["catalog_summary"]["total_records"], 783)
        self.assertEqual(report["catalog_summary"]["status_counts"]["Active"], 488)
        self.assertEqual(
            report["catalog_summary"]["status_counts"]["Ongoing Renewal"], 295
        )
        self.assertEqual(report["catalog_summary"]["invalid_nrn_count"], 0)


if __name__ == "__main__":
    unittest.main()
