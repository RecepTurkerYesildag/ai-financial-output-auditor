"""Two-stage Google ADK sequential workflow for auditing AI financial outputs.

Architecture (Google ADK 2.x Workflow):
  Stage 1 — Financial Analyst Agent:
    - Live Mode: Google ADK LlmAgent powered by Gemini with a Pydantic output_schema
      that saves structured JSON claims to session state via output_key.
    - Demo Mode: Clearly labelled DemoFinancialAnalystAgent (BaseAgent) that emits
      a synthetic analysis with deliberate numerical errors (no API call).

  Stage 2 — Deterministic Validation Agent:
    - Custom Google ADK BaseAgent subclass (ValidationAgent) that reads the original
      financial data and Stage 1's numerical claims from shared ADK session state,
      runs pure-Python calculations via validator.py, and persists the audit report
      through EventActions(state_delta=...). Zero LLM calls are used for validation.

Note: In Google ADK 2.x, `Workflow` with directed sequential edges
`[(START, stage_1), (stage_1, stage_2)]` is the documented successor to the
deprecated `SequentialAgent`.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import AsyncGenerator
from typing import Any, Optional

from dotenv import load_dotenv
from google.adk.agents import BaseAgent, InvocationContext, LlmAgent
from google.adk.events import Event, EventActions
from google.adk.models.google_llm import Gemini
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.workflow import START, Workflow
from google.genai import types
from pydantic import BaseModel, Field

from validator import (
    DEFAULT_TOLERANCE,
    FINANCIAL_ITEM_LABELS,
    SAMPLE_BANK_NAME,
    build_demo_analysis,
    validate_claims,
)

load_dotenv()

APP_NAME = "ai_financial_output_auditor"
DEFAULT_MODEL_NAME = "gemini-2.5-flash"


# ---------------------------------------------------------------------------
# Structured JSON Output Schema for Stage 1 (Financial Analyst Agent)
# ---------------------------------------------------------------------------
class NumericalClaims(BaseModel):
    """Structured numerical metrics calculated by the Financial Analyst Agent."""

    roa_pct: Optional[float] = Field(
        default=None,
        description="Return on Assets in percent, e.g. 1.20 for 1.20%.",
    )
    roe_pct: Optional[float] = Field(
        default=None,
        description="Return on Equity in percent, e.g. 12.00 for 12.00%.",
    )
    equity_multiplier: Optional[float] = Field(
        default=None,
        description="Equity Multiplier (Total Assets / Equity), e.g. 10.00.",
    )
    net_interest_income: Optional[float] = Field(
        default=None,
        description="Net Interest Income (Interest Income - Interest Expense) in Million TRY.",
    )
    equity_to_assets_pct: Optional[float] = Field(
        default=None,
        description="Equity-to-Assets Ratio in percent, e.g. 10.00 for 10.00%.",
    )
    balance_sheet_difference: Optional[float] = Field(
        default=None,
        description=(
            "Balance Sheet Equation gap: Total Assets - (Total Liabilities + Equity) "
            "in Million TRY (0.00 if balanced)."
        ),
    )


class ExtraClaim(BaseModel):
    """Optional extra numerical claim outside the six core metrics."""

    metric_name: str = Field(description="Name of the extra numerical metric.")
    value: Optional[float] = Field(default=None, description="Claimed numerical value.")


class FinancialAnalysisOutput(BaseModel):
    """Complete structured output schema returned by Stage 1."""

    analysis_summary: str = Field(
        description=(
            "Concise 3 to 5 sentence financial analysis of the bank's profitability, "
            "leverage, interest margin strength, and balance sheet health."
        )
    )
    claims: NumericalClaims
    additional_claims: list[ExtraClaim] = Field(
        default_factory=list,
        description="Leave empty unless reporting additional numerical metrics outside the core six.",
    )


ANALYST_INSTRUCTION = """You are a senior banking financial analyst.
Analyze the provided bank balance sheet and income statement (all figures in Million TRY).

Compute these six metrics accurately using the exact simplified definitions below:
1. roa_pct = (Net Income / Total Assets) * 100   [uses ending Total Assets]
2. roe_pct = (Net Income / Equity) * 100         [uses ending Equity]
3. equity_multiplier = Total Assets / Equity
4. net_interest_income = Interest Income - Interest Expense
5. equity_to_assets_pct = (Equity / Total Assets) * 100
6. balance_sheet_difference = Total Assets - (Total Liabilities + Equity)

Rules:
- Round numerical values to 2 decimal places.
- If a denominator is zero, return null for that ratio instead of guessing.
- Write a brief, clear, professional financial analysis (3 to 5 sentences) in `analysis_summary`.
- Return ONLY valid JSON conforming strictly to the output schema.
- Leave `additional_claims` as an empty list unless you make numerical claims outside the six core metrics.
"""


# ---------------------------------------------------------------------------
# Stage 1A: Live Financial Analyst Agent (Google ADK LlmAgent + Gemini)
# ---------------------------------------------------------------------------
def create_financial_analyst_agent(
    api_key: str,
    model_name: str = DEFAULT_MODEL_NAME,
) -> LlmAgent:
    """Create the live Stage 1 Google ADK LlmAgent powered by Gemini."""
    gemini_model = Gemini(
        model=model_name,
        client_kwargs={"api_key": api_key},
    )
    return LlmAgent(
        name="financial_analyst_agent",
        model=gemini_model,
        description=(
            "Analyzes structured bank financial data and outputs a brief narrative "
            "plus structured numerical claims in JSON."
        ),
        instruction=ANALYST_INSTRUCTION,
        output_schema=FinancialAnalysisOutput,
        output_key="analyst_output",
    )


# ---------------------------------------------------------------------------
# Stage 1B: Demo Financial Analyst Agent (No API Key Required)
# ---------------------------------------------------------------------------
class DemoFinancialAnalystAgent(BaseAgent):
    """Demo-only Stage 1 ADK BaseAgent emitting synthetic output with deliberate errors.

    Runs through the exact same Google ADK Workflow and Runner pipeline as
    live mode so recruiters can observe deterministic error detection offline.
    """

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        financial_data = ctx.session.state.get("financial_data", {})
        demo_output = build_demo_analysis(financial_data)

        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=json.dumps(demo_output, indent=2))],
            ),
            actions=EventActions(state_delta={"analyst_output": demo_output}),
        )


# ---------------------------------------------------------------------------
# Stage 2: Deterministic Validation Agent (Custom Google ADK BaseAgent)
# ---------------------------------------------------------------------------
class ValidationAgent(BaseAgent):
    """Deterministic Stage 2 ADK BaseAgent that audits Stage 1's numerical claims.

    Reads `financial_data` and `analyst_output` from shared ADK session state,
    recalculates all metrics in pure Python, and writes `validation_report` back
    to session state via EventActions(state_delta=...). Uses no LLM.
    """

    tolerance: float = DEFAULT_TOLERANCE

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        financial_data = ctx.session.state.get("financial_data", {})
        raw_output = ctx.session.state.get("analyst_output")

        parsed_output = _normalize_analyst_output(raw_output)
        claims = parsed_output.get("claims")
        additional_claims = parsed_output.get("additional_claims", [])

        report = validate_claims(
            financial_data=financial_data,
            ai_claims=claims,
            tolerance=self.tolerance,
            additional_claims=additional_claims,
        )

        summary_line = (
            f"Deterministic validation completed: "
            f"{report['passed_claims']}/{report['total_claims']} claims verified "
            f"({report['accuracy_pct']:.1f}% accuracy, {report['failed_claims']} failed)."
        )

        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=summary_line)],
            ),
            actions=EventActions(state_delta={"validation_report": report}),
        )


def _normalize_analyst_output(raw_output: Any) -> dict[str, Any]:
    """Normalize Stage 1 session state output (dict, Pydantic model, or JSON string)."""
    if isinstance(raw_output, BaseModel):
        return raw_output.model_dump(mode="json")
    if isinstance(raw_output, dict):
        return raw_output
    if isinstance(raw_output, str):
        try:
            loaded = json.loads(raw_output)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass
    return {"analysis_summary": "", "claims": None, "additional_claims": []}


# ---------------------------------------------------------------------------
# Workflow Assembly (Google ADK Workflow) & Runner Execution
# ---------------------------------------------------------------------------
def create_audit_workflow(
    demo_mode: bool = False,
    api_key: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    tolerance: float = DEFAULT_TOLERANCE,
) -> Workflow:
    """Build the two-stage sequential Google ADK Workflow (Stage 1 -> Stage 2)."""
    if demo_mode:
        stage_1: BaseAgent = DemoFinancialAnalystAgent(
            name="demo_financial_analyst_agent",
            description=(
                "Demo Stage 1 agent producing clearly labelled synthetic claims "
                "with deliberate calculation errors."
            ),
        )
    else:
        resolved_key = resolve_api_key(api_key)
        if not resolved_key:
            raise ValueError(
                "A Gemini API key is required for Live Gemini Mode. "
                "Enter your key in the sidebar, set GEMINI_API_KEY in your environment, "
                "or switch to Demo Mode."
            )
        stage_1 = create_financial_analyst_agent(
            api_key=resolved_key,
            model_name=model_name,
        )

    stage_2 = ValidationAgent(
        name="deterministic_validation_agent",
        description=(
            "Deterministic Python Stage 2 agent that independently recalculates "
            "bank financial ratios and validates Stage 1 numerical claims."
        ),
        tolerance=tolerance,
    )

    return Workflow(
        name="financial_output_audit_workflow",
        description=(
            "Two-stage sequential workflow: Financial Analyst Agent -> "
            "Deterministic Validation Agent."
        ),
        edges=[
            (START, stage_1),
            (stage_1, stage_2),
        ],
    )


def resolve_api_key(explicit_api_key: str | None = None) -> str:
    """Resolve Gemini API key from explicit input or environment variables."""
    if explicit_api_key and explicit_api_key.strip():
        return explicit_api_key.strip()
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def format_financial_prompt(financial_data: dict[str, float]) -> str:
    """Format structured financial data into a clean prompt for Stage 1."""
    lines = [
        f"Financial Statement Data for {SAMPLE_BANK_NAME} (in Million TRY):",
        "",
    ]
    for key, label in FINANCIAL_ITEM_LABELS.items():
        value = float(financial_data[key])
        lines.append(f"- {label}: {value:,.2f} Million TRY")
    lines.append("")
    lines.append(
        "Please calculate the six required financial metrics and provide a concise "
        "financial analysis in the requested JSON format."
    )
    return "\n".join(lines)


async def run_audit_workflow_async(
    financial_data: dict[str, float],
    demo_mode: bool = False,
    api_key: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Execute the Google ADK sequential Workflow asynchronously."""
    workflow = create_audit_workflow(
        demo_mode=demo_mode,
        api_key=api_key,
        model_name=model_name,
        tolerance=tolerance,
    )

    session_service = InMemorySessionService()
    runner = Runner(
        app_name=APP_NAME,
        node=workflow,
        session_service=session_service,
    )

    user_id = "auditor_user"
    session_id = f"audit-{uuid.uuid4().hex[:8]}"

    # Seed shared ADK session state with the original structured financial data
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=session_id,
        state={"financial_data": dict(financial_data)},
    )

    user_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=format_financial_prompt(financial_data))],
    )

    stages_executed: list[str] = []
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=user_message,
    ):
        if event.author and event.author not in stages_executed:
            stages_executed.append(event.author)

    final_session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=session_id,
    )
    final_state = final_session.state if final_session else {}

    analyst_output = _normalize_analyst_output(final_state.get("analyst_output"))
    validation_report = final_state.get("validation_report")
    if validation_report is None:
        # Defensive fallback if Stage 2 did not populate state
        validation_report = validate_claims(
            financial_data=financial_data,
            ai_claims=analyst_output.get("claims"),
            tolerance=tolerance,
            additional_claims=analyst_output.get("additional_claims"),
        )

    return {
        "mode": "demo" if demo_mode else "live",
        "model_name": "Demo Fixture (No API Call)" if demo_mode else model_name,
        "analysis_summary": analyst_output.get("analysis_summary", ""),
        "analyst_output": analyst_output,
        "validation_report": validation_report,
        "stages_executed": stages_executed,
    }


def run_audit_workflow(
    financial_data: dict[str, float],
    demo_mode: bool = False,
    api_key: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Synchronous wrapper around `run_audit_workflow_async` for Streamlit and scripts."""
    return asyncio.run(
        run_audit_workflow_async(
            financial_data=financial_data,
            demo_mode=demo_mode,
            api_key=api_key,
            model_name=model_name,
            tolerance=tolerance,
        )
    )
