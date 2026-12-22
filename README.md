# AI Financial Output Auditor

A lightweight, two-stage **Google Agent Development Kit (ADK)** project that analyzes a synthetic bank balance sheet with Gemini and **deterministically audits** every AI-generated numerical claim in pure Python.

Built as a clear, interview-ready portfolio project demonstrating how financial institutions can pair generative AI analysis with rule-based numerical guardrails.

---

## Project Overview

Large Language Models (LLMs) are strong at summarizing financial statements, but they can still make arithmetic errors, confuse ratios (for example, computing Debt-to-Equity instead of the Equity Multiplier), or overlook an unbalanced balance sheet.

**AI Financial Output Auditor** solves this with a clean two-stage sequential pipeline:

1. **Stage 1 — Financial Analyst Agent**: A Google ADK `LlmAgent` powered by Gemini computes six core banking metrics and produces a short financial narrative, returning structured JSON enforced by a Pydantic `output_schema`.
2. **Stage 2 — Deterministic Validation Agent**: A custom Google ADK `BaseAgent` subclass (`ValidationAgent`) independently recalculates every metric from the original financial data in pure Python, compares each AI claim against the ground truth within a documented rounding tolerance, and outputs a structured **PASS / FAIL** audit report.

No LLM is used in Stage 2 to decide numerical correctness.

---

## Architecture Diagram

```mermaid
flowchart LR
    UI["Streamlit Dashboard (app.py)"] --> Runner["Google ADK Runner + InMemorySessionService"]
    Runner --> WF["Google ADK Workflow (Sequential)"]

    subgraph WF["Google ADK Sequential Workflow (agents.py)"]
        direction LR
        S1["Stage 1: Financial Analyst Agent<br/>(LlmAgent + Gemini + Pydantic output_schema)<br/>or DemoFinancialAnalystAgent in Demo Mode"]
        State[("Shared ADK Session State<br/>financial_data -> analyst_output")]
        S2["Stage 2: Deterministic Validation Agent<br/>(Custom BaseAgent -> validator.py)<br/>Pure Python, Zero LLM Calls"]
        S1 -->|"output_key / state_delta"| State
        State --> S2
    end

    S2 -->|"validation_report via EventActions(state_delta)"| UI
```

---

## How the Google ADK Workflow Works (Interview Explanation)

If asked in an interview how this Google ADK architecture works, you can explain it in four simple steps:

1. **Shared Session State**: `InMemorySessionService` creates a session seeded with the original bank balance sheet (`financial_data`). Both agents read from and write to this shared state.
2. **Stage 1 (`LlmAgent`)**: Powered by Gemini, it receives the formatted financial statement, computes the six ratios, and returns JSON validated against a Pydantic `output_schema` (`FinancialAnalysisOutput`). Setting `output_key="analyst_output"` tells ADK to automatically store the parsed JSON into session state.
3. **Sequential Orchestration (`Workflow`)**: Google ADK 2.x's `Workflow` connects the stages with directed edges `[(START, stage_1), (stage_1, stage_2)]` (the documented ADK 2.x successor to the deprecated `SequentialAgent`), guaranteeing Stage 2 runs strictly after Stage 1 finishes.
4. **Stage 2 (`ValidationAgent(BaseAgent)`)**: A deterministic custom ADK agent subclasses `BaseAgent`, overrides `_run_async_impl`, reads both `financial_data` and `analyst_output` from session state, runs pure-Python financial formulas in `validator.py`, and emits an `Event` with `EventActions(state_delta={"validation_report": report})`.

In **Demo Mode**, Stage 1 is swapped for `DemoFinancialAnalystAgent` (also a `BaseAgent`) that outputs pre-defined synthetic claims with deliberate calculation mistakes. It still runs through the exact same Google ADK `Workflow`, `Runner`, and Stage 2 `ValidationAgent`, so recruiters can verify error detection with zero API setup.

---

## Technologies Used

- **Python** — Core application language
- **Google ADK (`google-adk`)** — `LlmAgent`, `BaseAgent`, `Workflow`, `Runner`, `InMemorySessionService`, `Event`, `EventActions`
- **Gemini API** — LLM reasoning for Stage 1 live analysis (default model: `gemini-2.5-flash`)
- **Pydantic** — Structured JSON `output_schema` for Stage 1 claims
- **Pandas** — Validation report table formatting and CSV export
- **Streamlit** — Interactive English-language dashboard
- **Python `unittest`** — Automated test suite

---

## Project Structure

```text
ai-financial-output-auditor/
├── app.py              # Streamlit dashboard UI (editable inputs, Demo/Live modes, KPIs, CSV export)
├── agents.py           # Google ADK two-stage sequential Workflow (Stage 1 + Stage 2)
├── validator.py        # Pure-Python financial ratio calculator, claim validator, and demo fixture
├── test_validator.py   # Automated unittest suite covering edge cases and ADK workflow execution
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template (no real keys)
├── .gitignore          # Excludes .env, virtual environments, and cache files
└── README.md           # Project documentation
```

---

## Installation Instructions

1. **Clone the repository**

```bash
git clone https://github.com/<your-username>/ai-financial-output-auditor.git
cd ai-financial-output-auditor
```

2. **Create and activate a virtual environment**

On Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

4. **Run the Streamlit dashboard**

```bash
streamlit run app.py
```

---

## API Key Configuration

- **Demo Mode (No API Key Needed)**: Select **Demo Mode (No API Key)** in the sidebar and click **Run Analysis** to see the full Google ADK workflow detect deliberate calculation mistakes offline.
- **Live Gemini Mode**: Provide your Gemini API key in either of two secure ways:
  1. **Masked UI Input**: Paste your key into the masked **Gemini API Key** field in the Streamlit sidebar (kept in memory only; never saved to disk).
  2. **Environment Variable / `.env` File**:
     ```bash
     cp .env.example .env
     ```
     Then edit `.env` locally and set:
     ```env
     GEMINI_API_KEY=your_real_gemini_api_key
     ```
- `.env` is listed in `.gitignore` so credentials are never committed to GitHub.

---

## Sample Financial Data & Formulas

The app ships with synthetic data for a fictional bank (**Anatolia Sample Bank**, all amounts in **Million TRY**):

| Item | Amount (Million TRY) |
|---|---:|
| Total Assets | 1,000 |
| Total Liabilities | 900 |
| Equity | 100 |
| Cash and Reserves | 100 |
| Loans | 700 |
| Securities | 200 |
| Interest Income | 80 |
| Interest Expense | 45 |
| Net Income | 12 |

### Financial Formulas & Rounding Tolerance

| Metric | Formula | Unit | Sample Ground Truth |
|---|---|---|---:|
| **Return on Assets (ROA)** | $(\text{Net Income} / \text{Total Assets}) \times 100$ | `%` | `1.20%` |
| **Return on Equity (ROE)** | $(\text{Net Income} / \text{Equity}) \times 100$ | `%` | `12.00%` |
| **Equity Multiplier (Leverage)** | $\text{Total Assets} / \text{Equity}$ | `x` | `10.00x` |
| **Net Interest Income** | $\text{Interest Income} - \text{Interest Expense}$ | `Million TRY` | `35.00` |
| **Equity-to-Assets Ratio** | $(\text{Equity} / \text{Total Assets}) \times 100$ | `%` | `10.00%` |
| **Balance Sheet Equation** | $\text{Total Assets} - (\text{Total Liabilities} + \text{Equity})$ | `Million TRY` | `0.00` |

- **Ending Balance Assumption**: For simplicity, **ROA** uses **ending Total Assets** and **ROE** uses **ending Equity** (rather than period-average balances).
- **Documented Rounding Tolerance**: Default tolerance is `±0.01` in each metric's reported unit (1 basis point for `%` metrics, `0.01x` for leverage, and `0.01 Million TRY` for currency figures).
- **Strict Failure Policy**: Missing claims, non-numeric/invalid values, division-by-zero denominators, unbalanced balance sheets (including `Cash + Loans + Securities != Total Assets`), and unsupported extra metrics are explicitly flagged as **FAIL** rather than silently accepted.

---

## Example Validation Results (Demo Mode)

Running **Demo Mode** on the default sample bank produces **3 PASS / 3 FAIL (50.0% accuracy)**:

| Metric | Unit | AI-Generated Value | Correct Value | Numerical Difference | Status | Explanation |
|---|---|---:|---:|---:|---|---|
| Return on Assets (ROA) | `%` | `1.80` | `1.20` | `+0.60` | **FAIL** | Exceeds `±0.01%` tolerance |
| Return on Equity (ROE) | `%` | `15.00` | `12.00` | `+3.00` | **FAIL** | Exceeds `±0.01%` tolerance |
| Equity Multiplier (Leverage) | `x` | `9.00` | `10.00` | `-1.00` | **FAIL** | Demo error: computed Liabilities/Equity instead of Assets/Equity |
| Net Interest Income | `Million TRY` | `35.00` | `35.00` | `+0.00` | **PASS** | Exact match |
| Equity-to-Assets Ratio | `%` | `10.00` | `10.00` | `+0.00` | **PASS** | Exact match |
| Balance Sheet Equation | `Million TRY` | `0.00` | `0.00` | `+0.00` | **PASS** | Assets = Liabilities + Equity and Asset components match Total Assets |

---

## Testing Instructions

Run the automated `unittest` suite from the project root:

```bash
python -m unittest discover -s . -p "test_*.py" -v
```

The test suite verifies:
- Correct numerical claims (100% PASS)
- Incorrect numerical claims (exact difference reporting and FAIL status)
- Missing claims (`None` and omitted keys)
- Invalid claims (strings, booleans, `NaN`) and unsupported extra metrics
- Division by zero (`Total Assets = 0` and `Equity = 0`)
- Rounding differences (within vs. outside `±0.01` tolerance)
- Unbalanced balance sheets (`Assets != Liabilities + Equity` and `Cash + Loans + Securities != Total Assets`)
- End-to-end Google ADK sequential `Workflow` execution in Demo Mode (no API key required)

---

## Assumptions and Limitations

- **Qualitative Statements Are Not Verified**: Numerical validation checks mathematical claims against the input financial data only. **It does not guarantee the correctness of every qualitative statement produced by an AI model** (such as strategic commentary, risk interpretations, or macroeconomic opinions).
- **Simplified Ratio Definitions**: ROA and ROE use ending balances rather than beginning/ending averages, which is standard for single-period textbook snapshots but differs from multi-period regulatory reporting.
- **Synthetic Data Only**: All default figures belong to a fictional bank (`Anatolia Sample Bank`). No real customer or institutional financial records are included.
- **Live Gemini Mode**: Live API calls require a valid `GEMINI_API_KEY` and active network access. Deliberate numerical errors are strictly isolated to Demo Mode and automated test fixtures—live AI outputs are never artificially altered.
