"""Deterministic financial calculations and numerical claim validation engine.

This module implements Stage 2's core verification logic using pure Python.
It never calls an LLM to decide numerical correctness.

Key simplification (documented for transparency):
- Return on Assets (ROA) uses ending Total Assets rather than average assets.
- Return on Equity (ROE) uses ending Equity rather than average equity.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

# Documented rounding tolerance in each metric's unit:
# - ±0.01 percentage points (1 basis point) for percentage metrics
# - ±0.01x for Equity Multiplier
# - ±0.01 Million TRY for currency amounts
DEFAULT_TOLERANCE: float = 0.01

# Synthetic sample bank financial data (in Million TRY)
SAMPLE_BANK_NAME: str = "Anatolia Sample Bank (Synthetic Data)"
SAMPLE_FINANCIAL_DATA: dict[str, float] = {
    "total_assets": 1000.0,
    "total_liabilities": 900.0,
    "equity": 100.0,
    "cash_and_reserves": 100.0,
    "loans": 700.0,
    "securities": 200.0,
    "interest_income": 80.0,
    "interest_expense": 45.0,
    "net_income": 12.0,
}

FINANCIAL_ITEM_LABELS: dict[str, str] = {
    "total_assets": "Total Assets",
    "total_liabilities": "Total Liabilities",
    "equity": "Equity",
    "cash_and_reserves": "Cash and Reserves",
    "loans": "Loans",
    "securities": "Securities",
    "interest_income": "Interest Income",
    "interest_expense": "Interest Expense",
    "net_income": "Net Income",
}

# Ordered specification of all supported financial metrics
METRIC_SPECS: dict[str, dict[str, str]] = {
    "roa_pct": {
        "name": "Return on Assets (ROA)",
        "unit": "%",
        "formula": "(Net Income / Total Assets) * 100",
    },
    "roe_pct": {
        "name": "Return on Equity (ROE)",
        "unit": "%",
        "formula": "(Net Income / Equity) * 100",
    },
    "equity_multiplier": {
        "name": "Equity Multiplier (Leverage)",
        "unit": "x",
        "formula": "Total Assets / Equity",
    },
    "net_interest_income": {
        "name": "Net Interest Income",
        "unit": "Million TRY",
        "formula": "Interest Income - Interest Expense",
    },
    "equity_to_assets_pct": {
        "name": "Equity-to-Assets Ratio",
        "unit": "%",
        "formula": "(Equity / Total Assets) * 100",
    },
    "balance_sheet_difference": {
        "name": "Balance Sheet Equation",
        "unit": "Million TRY",
        "formula": "Total Assets - (Total Liabilities + Equity)",
    },
}


def _parse_finite_float(value: Any) -> tuple[float | None, str | None]:
    """Validate and convert a value into a finite float.

    Rejects None, booleans, non-numeric strings, NaN, and +/- infinity.
    Returns (parsed_float, error_reason).
    """
    if value is None:
        return None, "missing"
    if isinstance(value, bool):
        return None, f"boolean value ({value!r}) is not a valid number"
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None, "empty string"
        try:
            num = float(stripped)
        except ValueError:
            return None, f"non-numeric value ({value!r})"
    else:
        return None, f"unsupported type ({type(value).__name__})"

    if not math.isfinite(num):
        return None, f"non-finite value ({value!r})"
    return num, None


def _normalize_financial_data(financial_data: dict[str, Any]) -> dict[str, float]:
    """Extract and validate all required financial statement items."""
    normalized: dict[str, float] = {}
    for key, label in FINANCIAL_ITEM_LABELS.items():
        if key not in financial_data:
            raise ValueError(f"Missing required financial data field: {label} ({key})")
        num, err = _parse_finite_float(financial_data[key])
        if err is not None or num is None:
            raise ValueError(f"Invalid value for {label} ({key}): {err}")
        normalized[key] = num
    return normalized


def calculate_financial_metrics(financial_data: dict[str, Any]) -> dict[str, Any]:
    """Independently compute the ground-truth financial ratios and balance checks.

    Uses ending Total Assets for ROA and ending Equity for ROE.
    Returns a dictionary containing:
      - metrics: dict[str, float | None]
      - undefined_reasons: dict[str, str]
      - asset_breakdown_sum: float
      - asset_breakdown_difference: float
      - liabilities_plus_equity: float
      - normalized_data: dict[str, float]
    """
    data = _normalize_financial_data(financial_data)

    total_assets = data["total_assets"]
    total_liabilities = data["total_liabilities"]
    equity = data["equity"]
    cash_and_reserves = data["cash_and_reserves"]
    loans = data["loans"]
    securities = data["securities"]
    interest_income = data["interest_income"]
    interest_expense = data["interest_expense"]
    net_income = data["net_income"]

    metrics: dict[str, float | None] = {}
    undefined_reasons: dict[str, str] = {}

    if total_assets == 0.0:
        metrics["roa_pct"] = None
        undefined_reasons["roa_pct"] = "Division by zero: Total Assets is 0."
        metrics["equity_to_assets_pct"] = None
        undefined_reasons["equity_to_assets_pct"] = "Division by zero: Total Assets is 0."
    else:
        metrics["roa_pct"] = (net_income / total_assets) * 100.0
        metrics["equity_to_assets_pct"] = (equity / total_assets) * 100.0

    if equity == 0.0:
        metrics["roe_pct"] = None
        undefined_reasons["roe_pct"] = "Division by zero: Equity is 0."
        metrics["equity_multiplier"] = None
        undefined_reasons["equity_multiplier"] = "Division by zero: Equity is 0."
    else:
        metrics["roe_pct"] = (net_income / equity) * 100.0
        metrics["equity_multiplier"] = total_assets / equity

    metrics["net_interest_income"] = interest_income - interest_expense

    liabilities_plus_equity = total_liabilities + equity
    metrics["balance_sheet_difference"] = total_assets - liabilities_plus_equity

    asset_breakdown_sum = cash_and_reserves + loans + securities
    asset_breakdown_difference = total_assets - asset_breakdown_sum

    return {
        "metrics": metrics,
        "undefined_reasons": undefined_reasons,
        "liabilities_plus_equity": liabilities_plus_equity,
        "asset_breakdown_sum": asset_breakdown_sum,
        "asset_breakdown_difference": asset_breakdown_difference,
        "normalized_data": data,
    }


def _validate_balance_sheet_claim(
    ai_value: float,
    correct_gap: float,
    total_assets: float,
    liabilities_plus_equity: float,
    asset_breakdown_sum: float,
    asset_breakdown_diff: float,
    tolerance: float,
) -> tuple[str, str]:
    """Validate both the AI claim and the underlying balance sheet identities."""
    diff_vs_actual = ai_value - correct_gap
    equation_balanced = abs(correct_gap) <= tolerance
    breakdown_balanced = abs(asset_breakdown_diff) <= tolerance
    claim_matches_gap = abs(diff_vs_actual) <= tolerance

    if not equation_balanced:
        if claim_matches_gap:
            explanation = (
                f"Unbalanced balance sheet: Total Assets ({total_assets:,.2f}) does not equal "
                f"Total Liabilities + Equity ({liabilities_plus_equity:,.2f}); gap is "
                f"{correct_gap:+,.2f} Million TRY. Although the AI reported this gap accurately, "
                f"the accounting identity Assets = Liabilities + Equity fails."
            )
        else:
            explanation = (
                f"Unbalanced balance sheet and inaccurate AI claim: Total Assets ({total_assets:,.2f}) "
                f"vs. Liabilities + Equity ({liabilities_plus_equity:,.2f}) gives an actual gap of "
                f"{correct_gap:+,.2f} Million TRY, but AI claimed {ai_value:,.2f} Million TRY "
                f"(difference: {diff_vs_actual:+,.2f} Million TRY)."
            )
        return "FAIL", explanation

    if not breakdown_balanced:
        explanation = (
            f"Asset breakdown mismatch: Total Assets ({total_assets:,.2f}) equals Liabilities + Equity "
            f"({liabilities_plus_equity:,.2f}), but Cash + Loans + Securities sum to "
            f"{asset_breakdown_sum:,.2f} Million TRY (gap: {asset_breakdown_diff:+,.2f} Million TRY)."
        )
        return "FAIL", explanation

    if claim_matches_gap:
        explanation = (
            f"Verified within tolerance (±{tolerance:.2f} Million TRY): balance sheet balances "
            f"(Assets = Liabilities + Equity = {total_assets:,.2f} Million TRY, and "
            f"Cash + Loans + Securities = {asset_breakdown_sum:,.2f} Million TRY)."
        )
        return "PASS", explanation

    explanation = (
        f"Discrepancy of {diff_vs_actual:+.4f} Million TRY exceeds tolerance (±{tolerance:.2f} Million TRY). "
        f"The balance sheet balances (0.00 Million TRY gap), but AI claimed {ai_value:.2f} Million TRY."
    )
    return "FAIL", explanation


def validate_claims(
    financial_data: dict[str, Any],
    ai_claims: dict[str, Any] | None,
    tolerance: float = DEFAULT_TOLERANCE,
    additional_claims: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministically compare AI numerical claims against ground-truth metrics.

    Flags missing, invalid, undefined (division by zero), unbalanced, and
    unsupported claims as FAIL rather than silently accepting them.
    """
    if tolerance < 0:
        raise ValueError("Tolerance must be non-negative.")

    calc = calculate_financial_metrics(financial_data)
    correct_metrics: dict[str, float | None] = calc["metrics"]
    undefined_reasons: dict[str, str] = calc["undefined_reasons"]
    norm_data: dict[str, float] = calc["normalized_data"]

    claims_dict: dict[str, Any] = ai_claims if isinstance(ai_claims, dict) else {}
    claims_container_invalid = ai_claims is not None and not isinstance(ai_claims, dict)

    results: list[dict[str, Any]] = []

    # 1. Validate all 6 required core metrics
    for key, spec in METRIC_SPECS.items():
        metric_name = spec["name"]
        unit = spec["unit"]
        correct_value = correct_metrics[key]

        if claims_container_invalid:
            results.append(
                {
                    "metric_key": key,
                    "metric_name": metric_name,
                    "unit": unit,
                    "ai_value": None,
                    "correct_value": correct_value,
                    "difference": None,
                    "status": "FAIL",
                    "explanation": (
                        "Invalid claims payload: expected a structured JSON object of numerical claims."
                    ),
                }
            )
            continue

        if key not in claims_dict or claims_dict[key] is None:
            if key in undefined_reasons:
                explanation = (
                    f"Missing claim and undefined metric: {undefined_reasons[key]} "
                    f"Cannot verify {metric_name}."
                )
            else:
                explanation = (
                    f"Missing claim: the AI output did not provide a value for {metric_name}."
                )
            results.append(
                {
                    "metric_key": key,
                    "metric_name": metric_name,
                    "unit": unit,
                    "ai_value": None,
                    "correct_value": correct_value,
                    "difference": None,
                    "status": "FAIL",
                    "explanation": explanation,
                }
            )
            continue

        raw_value = claims_dict[key]
        ai_value, parse_error = _parse_finite_float(raw_value)
        if parse_error is not None or ai_value is None:
            results.append(
                {
                    "metric_key": key,
                    "metric_name": metric_name,
                    "unit": unit,
                    "ai_value": str(raw_value),
                    "correct_value": correct_value,
                    "difference": None,
                    "status": "FAIL",
                    "explanation": (
                        f"Invalid claim for {metric_name}: expected a finite number, "
                        f"received {parse_error}."
                    ),
                }
            )
            continue

        if correct_value is None:
            reason = undefined_reasons.get(key, "Metric is mathematically undefined.")
            results.append(
                {
                    "metric_key": key,
                    "metric_name": metric_name,
                    "unit": unit,
                    "ai_value": ai_value,
                    "correct_value": None,
                    "difference": None,
                    "status": "FAIL",
                    "explanation": (
                        f"Undefined metric ({reason}) AI claimed {ai_value:.2f} {unit}, "
                        f"which is invalid when the denominator is zero."
                    ),
                }
            )
            continue

        difference = ai_value - correct_value

        if key == "balance_sheet_difference":
            status, explanation = _validate_balance_sheet_claim(
                ai_value=ai_value,
                correct_gap=correct_value,
                total_assets=norm_data["total_assets"],
                liabilities_plus_equity=calc["liabilities_plus_equity"],
                asset_breakdown_sum=calc["asset_breakdown_sum"],
                asset_breakdown_diff=calc["asset_breakdown_difference"],
                tolerance=tolerance,
            )
        elif abs(difference) <= tolerance:
            status = "PASS"
            if abs(difference) == 0.0:
                explanation = (
                    f"Exact match: {ai_value:.2f} {unit} matches the independently calculated value."
                )
            else:
                explanation = (
                    f"Verified within rounding tolerance (±{tolerance:.2f} {unit}): "
                    f"difference is {difference:+.4f} {unit}."
                )
        else:
            status = "FAIL"
            explanation = (
                f"Discrepancy of {difference:+.4f} {unit} exceeds rounding tolerance "
                f"(±{tolerance:.2f} {unit}). AI claimed {ai_value:.2f} {unit}, "
                f"but the correct value is {correct_value:.2f} {unit}."
            )

        results.append(
            {
                "metric_key": key,
                "metric_name": metric_name,
                "unit": unit,
                "ai_value": ai_value,
                "correct_value": correct_value,
                "difference": difference,
                "status": status,
                "explanation": explanation,
            }
        )

    # 2. Flag unsupported extra keys passed inside ai_claims
    for extra_key, extra_val in claims_dict.items():
        if extra_key not in METRIC_SPECS:
            results.append(
                {
                    "metric_key": str(extra_key),
                    "metric_name": f"Unsupported Claim ({extra_key})",
                    "unit": "",
                    "ai_value": extra_val,
                    "correct_value": None,
                    "difference": None,
                    "status": "FAIL",
                    "explanation": (
                        f"Unsupported claim: '{extra_key}' is not in the validated metric set "
                        f"and cannot be deterministically verified."
                    ),
                }
            )

    # 3. Flag unsupported claims returned via the schema's additional_claims list
    if additional_claims:
        for item in additional_claims:
            if not isinstance(item, dict):
                continue
            name = str(item.get("metric_name") or "unnamed_metric").strip()
            val = item.get("value")
            results.append(
                {
                    "metric_key": name,
                    "metric_name": f"Unsupported Claim ({name})",
                    "unit": "",
                    "ai_value": val,
                    "correct_value": None,
                    "difference": None,
                    "status": "FAIL",
                    "explanation": (
                        f"Unsupported claim: '{name}' is outside the 6 validated financial metrics "
                        f"and cannot be deterministically verified."
                    ),
                }
            )

    total_claims = len(results)
    passed_claims = sum(1 for row in results if row["status"] == "PASS")
    failed_claims = total_claims - passed_claims
    accuracy_pct = (passed_claims / total_claims) * 100.0 if total_claims > 0 else 0.0

    bs_diff = correct_metrics["balance_sheet_difference"]
    balance_sheet_balanced = (
        bs_diff is not None
        and abs(bs_diff) <= tolerance
        and abs(calc["asset_breakdown_difference"]) <= tolerance
    )

    return {
        "results": results,
        "total_claims": total_claims,
        "passed_claims": passed_claims,
        "failed_claims": failed_claims,
        "accuracy_pct": round(accuracy_pct, 2),
        "tolerance": tolerance,
        "balance_sheet_balanced": balance_sheet_balanced,
        "calculated_metrics": correct_metrics,
    }


def build_demo_analysis(financial_data: dict[str, Any]) -> dict[str, Any]:
    """Generate a clearly labelled DEMO analysis with deliberate numerical errors.

    This fixture is ONLY used in Demo Mode so recruiters can test the error
    detection pipeline without a Gemini API key. It never modifies live AI output.
    """
    calc = calculate_financial_metrics(financial_data)
    metrics = calc["metrics"]

    # Keep three metrics accurate (when defined) and introduce three realistic
    # banking calculation errors so both PASS and FAIL rows appear clearly.
    demo_roa = round((metrics["roa_pct"] + 0.60), 2) if metrics["roa_pct"] is not None else 1.80
    demo_roe = round((metrics["roe_pct"] + 3.00), 2) if metrics["roe_pct"] is not None else 15.00

    # Classic finance error: computing Debt-to-Equity (Liabilities / Equity)
    # instead of Equity Multiplier (Assets / Equity)
    equity = calc["normalized_data"]["equity"]
    liabilities = calc["normalized_data"]["total_liabilities"]
    demo_leverage = round(liabilities / equity, 2) if equity != 0 else 9.00

    demo_nii = round(metrics["net_interest_income"], 2)
    demo_eq_to_assets = (
        round(metrics["equity_to_assets_pct"], 2)
        if metrics["equity_to_assets_pct"] is not None
        else 10.00
    )
    # Claim 0.00 balance sheet difference (passes when balanced, catches error if unbalanced)
    demo_bs_diff = 0.00

    summary = (
        "[DEMO MODE — SYNTHETIC SAMPLE WITH DELIBERATE NUMERICAL ERRORS]\n\n"
        f"{SAMPLE_BANK_NAME} generated Net Interest Income of {demo_nii:.2f} Million TRY "
        f"and maintains an Equity-to-Assets Ratio of {demo_eq_to_assets:.2f}%. "
        f"Profitability appears strong with a reported ROA of {demo_roa:.2f}% and ROE of "
        f"{demo_roe:.2f}%, supported by an Equity Multiplier of {demo_leverage:.2f}x. "
        f"The balance sheet shows a reported imbalance of {demo_bs_diff:.2f} Million TRY.\n\n"
        "Note: This narrative is a pre-built demo output with intentional arithmetic errors "
        "in ROA, ROE, and Equity Multiplier (using Debt-to-Equity instead of Assets/Equity) "
        "to demonstrate Stage 2 deterministic validation without calling the Gemini API."
    )

    return {
        "analysis_summary": summary,
        "claims": {
            "roa_pct": demo_roa,
            "roe_pct": demo_roe,
            "equity_multiplier": demo_leverage,
            "net_interest_income": demo_nii,
            "equity_to_assets_pct": demo_eq_to_assets,
            "balance_sheet_difference": demo_bs_diff,
        },
        "additional_claims": [],
    }


def _format_number(value: Any) -> str:
    """Format numeric values consistently for display and CSV export."""
    if value is None:
        return "N/A"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.2f}"
    return str(value)


def results_to_dataframe(validation_report: dict[str, Any]) -> pd.DataFrame:
    """Convert a validation report dictionary into a clean Pandas DataFrame."""
    rows: list[dict[str, str]] = []
    for item in validation_report.get("results", []):
        diff = item.get("difference")
        diff_str = f"{diff:+.2f}" if isinstance(diff, (int, float)) else "N/A"
        rows.append(
            {
                "Metric": item["metric_name"],
                "Unit": item["unit"],
                "AI-Generated Value": _format_number(item["ai_value"]),
                "Correct Value": _format_number(item["correct_value"]),
                "Numerical Difference": diff_str,
                "Status": item["status"],
                "Explanation": item["explanation"],
            }
        )
    return pd.DataFrame(rows)
