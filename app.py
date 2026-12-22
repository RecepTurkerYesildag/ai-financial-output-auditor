"""Streamlit dashboard for AI Financial Output Auditor.

Provides an interactive, recruiter-friendly English UI to:
1. Edit synthetic bank financial statement figures.
2. Run the two-stage Google ADK workflow in either:
   - Demo Mode (no API key required; clearly labelled synthetic errors), or
   - Live Gemini Mode (Google ADK LlmAgent powered by Gemini API).
3. Inspect Stage 1 AI analysis alongside Stage 2 deterministic validation KPIs,
   color-coded PASS/FAIL audit table, and downloadable CSV report.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from agents import DEFAULT_MODEL_NAME, resolve_api_key, run_audit_workflow
from validator import (
    DEFAULT_TOLERANCE,
    FINANCIAL_ITEM_LABELS,
    SAMPLE_BANK_NAME,
    SAMPLE_FINANCIAL_DATA,
    results_to_dataframe,
)

st.set_page_config(
    page_title="AI Financial Output Auditor",
    page_icon="📊",
    layout="wide",
)


def _style_status_cell(val: str) -> str:
    """Apply clear green/red visual styling to PASS and FAIL status cells."""
    if val == "PASS":
        return "background-color: #d1fae5; color: #065f46; font-weight: 700;"
    if val == "FAIL":
        return "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
    return ""


def _init_financial_inputs() -> None:
    """Initialize editable financial statement values in Streamlit session state."""
    for key, default_val in SAMPLE_FINANCIAL_DATA.items():
        widget_key = f"fin_{key}"
        if widget_key not in st.session_state:
            st.session_state[widget_key] = float(default_val)


def _reset_financial_inputs() -> None:
    """Reset all editable financial fields back to the default synthetic bank values."""
    for key, default_val in SAMPLE_FINANCIAL_DATA.items():
        st.session_state[f"fin_{key}"] = float(default_val)


def _collect_financial_data() -> dict[str, float]:
    """Read current edited values from Streamlit session state."""
    return {
        key: float(st.session_state[f"fin_{key}"])
        for key in FINANCIAL_ITEM_LABELS
    }


def main() -> None:
    _init_financial_inputs()

    st.title("AI Financial Output Auditor")
    st.caption(
        "Two-stage Google ADK sequential workflow: Stage 1 analyzes bank financials, "
        "and Stage 2 deterministically verifies every numerical claim in Python."
    )

    # ------------------------------------------------------------------
    # Sidebar: Execution Mode, API Key, Tolerance & Workflow Notes
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("Workflow Configuration")

        mode_label = st.radio(
            "Execution Mode",
            options=[
                "Demo Mode (No API Key)",
                "Live Gemini Mode (Google ADK)",
            ],
            index=0,
            help=(
                "Demo Mode uses a pre-built synthetic analysis with deliberate numerical "
                "errors so you can test Stage 2 validation without an API key. "
                "Live Gemini Mode runs Stage 1 using Google ADK's LlmAgent and the Gemini API."
            ),
        )
        demo_mode = mode_label.startswith("Demo")

        env_key_present = bool(resolve_api_key())
        api_key_input = ""
        model_name = DEFAULT_MODEL_NAME

        if demo_mode:
            st.info(
                "**Demo Mode Active**\n\n"
                "Uses a clearly labelled synthetic sample containing deliberate calculation "
                "errors (ROA, ROE, and Equity Multiplier). No external API calls are made."
            )
        else:
            api_key_input = st.text_input(
                "Gemini API Key",
                type="password",
                placeholder="Enter your GEMINI_API_KEY",
                help=(
                    "Masked input — kept only in memory for this run and never saved to disk. "
                    "Leave blank if GEMINI_API_KEY is already set in your environment or .env file."
                ),
            )
            if env_key_present and not api_key_input:
                st.success("Using API key detected from environment (.env).")
            elif not api_key_input:
                st.warning("Enter a Gemini API key above or set GEMINI_API_KEY in .env.")

            model_name = st.selectbox(
                "Gemini Model",
                options=["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
                index=0,
            )

        tolerance = st.number_input(
            "Rounding Tolerance (± unit)",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_TOLERANCE,
            step=0.01,
            format="%.2f",
            help=(
                "Maximum allowed absolute difference before flagging FAIL "
                "(e.g., 0.01 = 1 basis point for percentages, 0.01x for leverage, "
                "0.01 Million TRY for currency amounts)."
            ),
        )

        st.divider()
        st.markdown(
            "**Assumptions & Limitations**\n"
            "- Uses **ending** Total Assets and **ending** Equity for simplified ROA & ROE.\n"
            "- Synthetic bank data only (no real institution data).\n"
            "- **Important:** Numerical validation verifies arithmetic claims only; "
            "it does **not** guarantee the correctness of every qualitative statement "
            "produced by an AI model."
        )

    # ------------------------------------------------------------------
    # Section 1: Editable Sample Financial Data
    # ------------------------------------------------------------------
    header_col, reset_col = st.columns([4, 1])
    with header_col:
        st.subheader(f"1. Bank Financial Data — {SAMPLE_BANK_NAME}")
        st.caption("All values are in Million TRY. Edit any figure to test edge cases (e.g., unbalanced sheets or zero equity).")
    with reset_col:
        st.write("")
        st.button("Reset Sample Data", on_click=_reset_financial_inputs, width="stretch")

    col_bs_1, col_bs_2, col_is = st.columns(3)

    with col_bs_1:
        st.markdown("**Balance Sheet Totals**")
        st.number_input("Total Assets (Million TRY)", key="fin_total_assets", step=10.0, format="%.2f")
        st.number_input("Total Liabilities (Million TRY)", key="fin_total_liabilities", step=10.0, format="%.2f")
        st.number_input("Equity (Million TRY)", key="fin_equity", step=10.0, format="%.2f")

    with col_bs_2:
        st.markdown("**Asset Composition**")
        st.number_input("Cash and Reserves (Million TRY)", key="fin_cash_and_reserves", step=10.0, format="%.2f")
        st.number_input("Loans (Million TRY)", key="fin_loans", step=10.0, format="%.2f")
        st.number_input("Securities (Million TRY)", key="fin_securities", step=10.0, format="%.2f")

    with col_is:
        st.markdown("**Income Statement**")
        st.number_input("Interest Income (Million TRY)", key="fin_interest_income", step=5.0, format="%.2f")
        st.number_input("Interest Expense (Million TRY)", key="fin_interest_expense", step=5.0, format="%.2f")
        st.number_input("Net Income (Million TRY)", key="fin_net_income", step=1.0, format="%.2f")

    financial_data = _collect_financial_data()

    # Live quick check of accounting identity before running
    bs_gap = financial_data["total_assets"] - (
        financial_data["total_liabilities"] + financial_data["equity"]
    )
    asset_sum_gap = financial_data["total_assets"] - (
        financial_data["cash_and_reserves"]
        + financial_data["loans"]
        + financial_data["securities"]
    )
    if abs(bs_gap) > tolerance or abs(asset_sum_gap) > tolerance:
        st.warning(
            f"Balance sheet check notice: Assets - (Liabilities + Equity) = {bs_gap:+,.2f} Million TRY; "
            f"Assets - (Cash + Loans + Securities) = {asset_sum_gap:+,.2f} Million TRY. "
            f"Stage 2 will flag this imbalance."
        )

    # ------------------------------------------------------------------
    # Run Analysis Action
    # ------------------------------------------------------------------
    st.divider()
    button_label = (
        "Run Analysis (Demo Mode)"
        if demo_mode
        else "Run Analysis (Live Gemini via Google ADK)"
    )
    run_clicked = st.button(button_label, type="primary", width="stretch")

    if run_clicked:
        spinner_msg = (
            "Running two-stage Google ADK Workflow (Demo Mode)..."
            if demo_mode
            else f"Running two-stage Google ADK Workflow with {model_name}..."
        )
        try:
            with st.spinner(spinner_msg):
                workflow_result = run_audit_workflow(
                    financial_data=financial_data,
                    demo_mode=demo_mode,
                    api_key=api_key_input,
                    model_name=model_name,
                    tolerance=tolerance,
                )
            st.session_state["last_result"] = workflow_result
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(
                f"Workflow execution failed: {exc}\n\n"
                "Please verify your Gemini API key, model access, and network connection, "
                "or switch to Demo Mode to test offline."
            )

    # ------------------------------------------------------------------
    # Section 2 & 3: Results Display
    # ------------------------------------------------------------------
    result = st.session_state.get("last_result")
    if not result:
        st.info(
            "Click **Run Analysis** above to execute the two-stage Google ADK workflow "
            "and audit the generated financial claims."
        )
        return

    is_demo_result = result["mode"] == "demo"
    if is_demo_result:
        st.warning(
            "**DEMO MODE RESULT — NOT GENERATED BY GEMINI**\n\n"
            "The Stage 1 output below is a synthetic demonstration fixture containing "
            "deliberately incorrect numerical claims so you can verify Stage 2's error "
            "detection without an API key."
        )
    else:
        st.success(
            f"**LIVE GEMINI RESULT** — Generated by Google ADK `LlmAgent` (`{result['model_name']}`) "
            "and audited by deterministic Python Stage 2 `ValidationAgent`."
        )

    report = result["validation_report"]

    # KPI Summary Cards
    st.subheader("2. Validation Summary")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Verified Claims (PASS)", report["passed_claims"])
    kpi2.metric("Incorrect Claims (FAIL)", report["failed_claims"])
    kpi3.metric("Validation Accuracy", f"{report['accuracy_pct']:.1f}%")
    kpi4.metric(
        "Balance Sheet Status",
        "Balanced" if report["balance_sheet_balanced"] else "Unbalanced",
    )

    # Stage 1 Output
    st.subheader("3. Stage 1 — AI-Generated Financial Analysis")
    with st.container(border=True):
        st.markdown(result["analysis_summary"] or "_No narrative summary returned._")

    with st.expander("View Stage 1 Structured JSON Claims & Executed ADK Stages"):
        st.markdown(f"**ADK Stages Executed:** `{' -> '.join(result['stages_executed'])}`")
        st.json(result["analyst_output"])

    # Stage 2 Validation Results Table
    st.subheader("4. Stage 2 — Deterministic Validation Results")
    st.caption(
        f"Rounding tolerance: ±{report['tolerance']:.2f} in each metric's unit. "
        "All values are recalculated independently in pure Python (no LLM used for validation)."
    )

    results_df: pd.DataFrame = results_to_dataframe(report)
    styled_df = results_df.style.map(_style_status_cell, subset=["Status"])
    st.dataframe(styled_df, width="stretch", hide_index=True)

    # CSV Report Download
    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
    report_filename = (
        "validation_report_demo.csv"
        if is_demo_result
        else "validation_report_gemini.csv"
    )
    st.download_button(
        label="Download Validation Report (CSV)",
        data=csv_bytes,
        file_name=report_filename,
        mime="text/csv",
    )

    st.caption(
        "Disclaimer: Deterministic numerical validation checks mathematical accuracy against "
        "the supplied figures only. It does not guarantee the factual or analytical correctness "
        "of every qualitative statement written by an AI model."
    )


if __name__ == "__main__":
    main()
