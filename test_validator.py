"""Automated unit and workflow tests for AI Financial Output Auditor.

Covers:
1. Correct numerical claims
2. Incorrect numerical claims
3. Missing claims
4. Invalid and unsupported claims
5. Division by zero (Total Assets = 0 and Equity = 0)
6. Rounding differences (within vs. outside documented tolerance)
7. Unbalanced balance sheets (both Assets != Liabilities + Equity and asset breakdown mismatch)
8. End-to-end Google ADK sequential Workflow execution (in Demo Mode, no API key required)
"""

from __future__ import annotations

import unittest

from agents import (
    DEFAULT_MODEL_NAME,
    DemoFinancialAnalystAgent,
    ValidationAgent,
    create_audit_workflow,
    run_audit_workflow,
)
from validator import (
    DEFAULT_TOLERANCE,
    SAMPLE_FINANCIAL_DATA,
    calculate_financial_metrics,
    results_to_dataframe,
    validate_claims,
)


def _status_by_key(report: dict) -> dict[str, str]:
    """Helper returning a mapping of metric_key -> PASS/FAIL status."""
    return {row["metric_key"]: row["status"] for row in report["results"]}


def _row_by_key(report: dict, key: str) -> dict:
    """Helper returning the single validation row for a given metric_key."""
    for row in report["results"]:
        if row["metric_key"] == key:
            return row
    raise KeyError(f"Metric key not found in report: {key}")


class TestFinancialValidator(unittest.TestCase):
    """Tests for deterministic ratio calculations and claim validation."""

    def test_sample_financial_metrics_calculation(self) -> None:
        calc = calculate_financial_metrics(SAMPLE_FINANCIAL_DATA)
        metrics = calc["metrics"]

        self.assertAlmostEqual(metrics["roa_pct"], 1.20, places=6)
        self.assertAlmostEqual(metrics["roe_pct"], 12.00, places=6)
        self.assertAlmostEqual(metrics["equity_multiplier"], 10.00, places=6)
        self.assertAlmostEqual(metrics["net_interest_income"], 35.00, places=6)
        self.assertAlmostEqual(metrics["equity_to_assets_pct"], 10.00, places=6)
        self.assertAlmostEqual(metrics["balance_sheet_difference"], 0.00, places=6)

    def test_all_correct_numerical_claims_pass(self) -> None:
        correct_claims = {
            "roa_pct": 1.20,
            "roe_pct": 12.00,
            "equity_multiplier": 10.00,
            "net_interest_income": 35.00,
            "equity_to_assets_pct": 10.00,
            "balance_sheet_difference": 0.00,
        }
        report = validate_claims(SAMPLE_FINANCIAL_DATA, correct_claims)

        self.assertEqual(report["total_claims"], 6)
        self.assertEqual(report["passed_claims"], 6)
        self.assertEqual(report["failed_claims"], 0)
        self.assertEqual(report["accuracy_pct"], 100.0)
        self.assertTrue(report["balance_sheet_balanced"])

    def test_incorrect_numerical_claims_fail(self) -> None:
        flawed_claims = {
            "roa_pct": 2.50,  # Wrong (correct: 1.20)
            "roe_pct": 15.00,  # Wrong (correct: 12.00)
            "equity_multiplier": 9.00,  # Wrong: Debt-to-Equity instead of Assets/Equity (10.00)
            "net_interest_income": 35.00,  # Correct
            "equity_to_assets_pct": 10.00,  # Correct
            "balance_sheet_difference": 0.00,  # Correct
        }
        report = validate_claims(SAMPLE_FINANCIAL_DATA, flawed_claims)
        statuses = _status_by_key(report)

        self.assertEqual(statuses["roa_pct"], "FAIL")
        self.assertEqual(statuses["roe_pct"], "FAIL")
        self.assertEqual(statuses["equity_multiplier"], "FAIL")
        self.assertEqual(statuses["net_interest_income"], "PASS")
        self.assertEqual(statuses["equity_to_assets_pct"], "PASS")
        self.assertEqual(statuses["balance_sheet_difference"], "PASS")

        self.assertEqual(report["passed_claims"], 3)
        self.assertEqual(report["failed_claims"], 3)
        self.assertEqual(report["accuracy_pct"], 50.0)

        roa_row = _row_by_key(report, "roa_pct")
        self.assertAlmostEqual(roa_row["difference"], 1.30, places=4)

    def test_missing_claims_are_flagged_as_fail(self) -> None:
        partial_claims = {
            "roa_pct": 1.20,
            "roe_pct": None,  # Explicitly None -> missing
            # equity_multiplier omitted completely
            "net_interest_income": 35.00,
            "equity_to_assets_pct": 10.00,
            "balance_sheet_difference": 0.00,
        }
        report = validate_claims(SAMPLE_FINANCIAL_DATA, partial_claims)
        statuses = _status_by_key(report)

        self.assertEqual(statuses["roe_pct"], "FAIL")
        self.assertEqual(statuses["equity_multiplier"], "FAIL")
        self.assertIn("Missing claim", _row_by_key(report, "roe_pct")["explanation"])
        self.assertIn("Missing claim", _row_by_key(report, "equity_multiplier")["explanation"])
        self.assertEqual(report["passed_claims"], 4)
        self.assertEqual(report["failed_claims"], 2)

    def test_invalid_and_unsupported_claims_are_flagged_as_fail(self) -> None:
        claims_with_invalid_and_extra = {
            "roa_pct": "not-a-number",  # Invalid string
            "roe_pct": True,  # Invalid boolean
            "equity_multiplier": float("nan"),  # Invalid NaN
            "net_interest_income": 35.00,
            "equity_to_assets_pct": 10.00,
            "balance_sheet_difference": 0.00,
            "cost_to_income_ratio": 42.5,  # Unsupported extra metric
        }
        report = validate_claims(
            SAMPLE_FINANCIAL_DATA,
            claims_with_invalid_and_extra,
            additional_claims=[{"metric_name": "net_interest_margin", "value": 3.5}],
        )
        statuses = _status_by_key(report)

        self.assertEqual(statuses["roa_pct"], "FAIL")
        self.assertEqual(statuses["roe_pct"], "FAIL")
        self.assertEqual(statuses["equity_multiplier"], "FAIL")
        self.assertEqual(statuses["cost_to_income_ratio"], "FAIL")
        self.assertEqual(statuses["net_interest_margin"], "FAIL")
        self.assertIn("Invalid claim", _row_by_key(report, "roa_pct")["explanation"])
        self.assertIn("Unsupported claim", _row_by_key(report, "cost_to_income_ratio")["explanation"])
        self.assertIn("Unsupported claim", _row_by_key(report, "net_interest_margin")["explanation"])
        self.assertEqual(report["total_claims"], 8)
        self.assertEqual(report["passed_claims"], 3)
        self.assertEqual(report["failed_claims"], 5)

    def test_division_by_zero_zero_equity(self) -> None:
        zero_equity_data = dict(SAMPLE_FINANCIAL_DATA)
        zero_equity_data["equity"] = 0.0
        zero_equity_data["total_liabilities"] = 1000.0

        claims = {
            "roa_pct": 1.20,
            "roe_pct": 0.00,  # Invalid finite claim when Equity = 0
            "equity_multiplier": None,  # Missing + undefined
            "net_interest_income": 35.00,
            "equity_to_assets_pct": 0.00,
            "balance_sheet_difference": 0.00,
        }
        report = validate_claims(zero_equity_data, claims)
        statuses = _status_by_key(report)

        self.assertEqual(statuses["roe_pct"], "FAIL")
        self.assertEqual(statuses["equity_multiplier"], "FAIL")
        self.assertIsNone(_row_by_key(report, "roe_pct")["correct_value"])
        self.assertIn("Division by zero", _row_by_key(report, "roe_pct")["explanation"])
        self.assertIn("Division by zero", _row_by_key(report, "equity_multiplier")["explanation"])
        self.assertEqual(statuses["roa_pct"], "PASS")
        self.assertEqual(statuses["net_interest_income"], "PASS")

    def test_division_by_zero_zero_total_assets(self) -> None:
        zero_assets_data = {
            "total_assets": 0.0,
            "total_liabilities": 0.0,
            "equity": 0.0,
            "cash_and_reserves": 0.0,
            "loans": 0.0,
            "securities": 0.0,
            "interest_income": 10.0,
            "interest_expense": 4.0,
            "net_income": 2.0,
        }
        claims = {
            "roa_pct": 0.0,
            "roe_pct": 0.0,
            "equity_multiplier": 0.0,
            "net_interest_income": 6.0,
            "equity_to_assets_pct": 0.0,
            "balance_sheet_difference": 0.0,
        }
        report = validate_claims(zero_assets_data, claims)
        statuses = _status_by_key(report)

        self.assertEqual(statuses["roa_pct"], "FAIL")
        self.assertEqual(statuses["roe_pct"], "FAIL")
        self.assertEqual(statuses["equity_multiplier"], "FAIL")
        self.assertEqual(statuses["equity_to_assets_pct"], "FAIL")
        self.assertEqual(statuses["net_interest_income"], "PASS")
        self.assertEqual(statuses["balance_sheet_difference"], "PASS")

    def test_rounding_differences_within_and_outside_tolerance(self) -> None:
        # Net Income = 12.345 / Total Assets = 1000 -> true ROA = 1.2345%
        data = dict(SAMPLE_FINANCIAL_DATA)
        data["net_income"] = 12.345

        # Within DEFAULT_TOLERANCE (0.01): diff = 0.0045 -> PASS
        within_tol_claims = {
            "roa_pct": 1.23,
            "roe_pct": 12.35,  # true 12.345 -> diff +0.005 <= 0.01 -> PASS
            "equity_multiplier": 10.00,
            "net_interest_income": 35.00,
            "equity_to_assets_pct": 10.00,
            "balance_sheet_difference": 0.00,
        }
        report_pass = validate_claims(data, within_tol_claims, tolerance=DEFAULT_TOLERANCE)
        self.assertEqual(_status_by_key(report_pass)["roa_pct"], "PASS")
        self.assertEqual(_status_by_key(report_pass)["roe_pct"], "PASS")
        self.assertIn("rounding tolerance", _row_by_key(report_pass, "roa_pct")["explanation"])

        # Outside DEFAULT_TOLERANCE (0.01): diff = 0.0555 -> FAIL
        outside_tol_claims = dict(within_tol_claims)
        outside_tol_claims["roa_pct"] = 1.29
        report_fail = validate_claims(data, outside_tol_claims, tolerance=DEFAULT_TOLERANCE)
        self.assertEqual(_status_by_key(report_fail)["roa_pct"], "FAIL")

    def test_unbalanced_balance_sheet_assets_vs_liabilities_plus_equity(self) -> None:
        unbalanced_data = dict(SAMPLE_FINANCIAL_DATA)
        unbalanced_data["total_assets"] = 1050.0  # Liabilities (900) + Equity (100) = 1000 -> gap +50

        # Case A: AI wrongly claims 0.00 gap
        claims_wrong_gap = {
            "roa_pct": round((12.0 / 1050.0) * 100, 2),
            "roe_pct": 12.00,
            "equity_multiplier": 10.50,
            "net_interest_income": 35.00,
            "equity_to_assets_pct": round((100.0 / 1050.0) * 100, 2),
            "balance_sheet_difference": 0.00,
        }
        report_a = validate_claims(unbalanced_data, claims_wrong_gap)
        self.assertFalse(report_a["balance_sheet_balanced"])
        self.assertEqual(_status_by_key(report_a)["balance_sheet_difference"], "FAIL")
        self.assertIn(
            "Unbalanced balance sheet",
            _row_by_key(report_a, "balance_sheet_difference")["explanation"],
        )

        # Case B: Even if AI correctly reports the +50 gap, the balance sheet identity still fails
        claims_exact_gap = dict(claims_wrong_gap)
        claims_exact_gap["balance_sheet_difference"] = 50.00
        report_b = validate_claims(unbalanced_data, claims_exact_gap)
        self.assertFalse(report_b["balance_sheet_balanced"])
        self.assertEqual(_status_by_key(report_b)["balance_sheet_difference"], "FAIL")
        self.assertIn(
            "accounting identity",
            _row_by_key(report_b, "balance_sheet_difference")["explanation"],
        )

    def test_unbalanced_asset_breakdown_is_flagged(self) -> None:
        bad_breakdown_data = dict(SAMPLE_FINANCIAL_DATA)
        bad_breakdown_data["loans"] = 750.0  # Cash(100) + Loans(750) + Securities(200) = 1050 != 1000

        claims = {
            "roa_pct": 1.20,
            "roe_pct": 12.00,
            "equity_multiplier": 10.00,
            "net_interest_income": 35.00,
            "equity_to_assets_pct": 10.00,
            "balance_sheet_difference": 0.00,
        }
        report = validate_claims(bad_breakdown_data, claims)
        self.assertFalse(report["balance_sheet_balanced"])
        self.assertEqual(_status_by_key(report)["balance_sheet_difference"], "FAIL")
        self.assertIn(
            "Asset breakdown mismatch",
            _row_by_key(report, "balance_sheet_difference")["explanation"],
        )

    def test_results_to_dataframe_columns(self) -> None:
        report = validate_claims(
            SAMPLE_FINANCIAL_DATA,
            {
                "roa_pct": 1.20,
                "roe_pct": 12.00,
                "equity_multiplier": 10.00,
                "net_interest_income": 35.00,
                "equity_to_assets_pct": 10.00,
                "balance_sheet_difference": 0.00,
            },
        )
        df = results_to_dataframe(report)
        self.assertEqual(len(df), 6)
        self.assertEqual(
            list(df.columns),
            [
                "Metric",
                "Unit",
                "AI-Generated Value",
                "Correct Value",
                "Numerical Difference",
                "Status",
                "Explanation",
            ],
        )


class TestGoogleADKSequentialWorkflow(unittest.TestCase):
    """End-to-end tests for the Google ADK sequential Workflow (Demo Mode)."""

    def test_workflow_structure_uses_adk_sequential_workflow(self) -> None:
        from google.adk.workflow import START, Workflow

        workflow = create_audit_workflow(demo_mode=True)
        self.assertIsInstance(workflow, Workflow)
        self.assertEqual(workflow.name, "financial_output_audit_workflow")
        self.assertEqual(len(workflow.edges), 2)
        self.assertEqual(workflow.edges[0][0], START)
        self.assertIsInstance(workflow.edges[0][1], DemoFinancialAnalystAgent)
        self.assertIsInstance(workflow.edges[1][1], ValidationAgent)

    def test_demo_mode_workflow_detects_deliberate_errors(self) -> None:
        result = run_audit_workflow(SAMPLE_FINANCIAL_DATA, demo_mode=True)

        self.assertEqual(result["mode"], "demo")
        self.assertIn("DEMO MODE", result["analysis_summary"])
        self.assertEqual(
            result["stages_executed"],
            ["demo_financial_analyst_agent", "deterministic_validation_agent"],
        )

        report = result["validation_report"]
        self.assertEqual(report["total_claims"], 6)
        self.assertEqual(report["passed_claims"], 3)
        self.assertEqual(report["failed_claims"], 3)
        self.assertEqual(report["accuracy_pct"], 50.0)

        statuses = _status_by_key(report)
        self.assertEqual(statuses["roa_pct"], "FAIL")
        self.assertEqual(statuses["roe_pct"], "FAIL")
        self.assertEqual(statuses["equity_multiplier"], "FAIL")
        self.assertEqual(statuses["net_interest_income"], "PASS")
        self.assertEqual(statuses["equity_to_assets_pct"], "PASS")
        self.assertEqual(statuses["balance_sheet_difference"], "PASS")

    def test_live_mode_requires_api_key_when_missing(self) -> None:
        # Ensure live mode raises a clear error if no API key is provided and env has none
        import os

        orig_gemini = os.environ.pop("GEMINI_API_KEY", None)
        orig_google = os.environ.pop("GOOGLE_API_KEY", None)
        try:
            with self.assertRaises(ValueError):
                create_audit_workflow(demo_mode=False, api_key="", model_name=DEFAULT_MODEL_NAME)
        finally:
            if orig_gemini is not None:
                os.environ["GEMINI_API_KEY"] = orig_gemini
            if orig_google is not None:
                os.environ["GOOGLE_API_KEY"] = orig_google


if __name__ == "__main__":
    unittest.main()
