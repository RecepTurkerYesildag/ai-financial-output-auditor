# AI Financial Output Auditor

An LLM can write a convincing paragraph about a bank's balance sheet and still get
the leverage ratio wrong. This app lets Gemini analyze a small balance sheet, then
recalculates every number in plain Python and marks each claim PASS or FAIL.

## Why I built this

I studied economics and have worked in financial risk and audit, treasury and
investment advisory. In finance a number is only useful if someone can trace it
back to its inputs. I wanted to apply that habit to AI output: let the model
explain, but do not let it be the judge of its own arithmetic.

## How it works

1. An analyst agent (Google ADK `LlmAgent`) returns six metrics and a short comment
   in a fixed JSON schema.
2. A validator agent with no LLM recalculates the metrics from the original figures
   and compares them within a tolerance of ±0.01.

Demo Mode replaces the first step with fixed claims, three of them wrong, so you can
try the app without an API key.

## Run it

```bash
git clone https://github.com/RecepTurkerYesildag/ai-financial-output-auditor.git
cd ai-financial-output-auditor
pip install -r requirements.txt
streamlit run app.py
```

For Live Mode, put `GEMINI_API_KEY` in a `.env` file or paste it into the sidebar.

## Demo result

The sample bank is fictional. Amounts are in million TRY.

| Metric | Claimed | Correct | Result |
| --- | ---: | ---: | --- |
| Return on assets (%) | 1.80 | 1.20 | FAIL |
| Return on equity (%) | 15.00 | 12.00 | FAIL |
| Equity multiplier (x) | 9.00 | 10.00 | FAIL |
| Net interest income | 35.00 | 35.00 | PASS |
| Equity to assets (%) | 10.00 | 10.00 | PASS |
| Balance sheet gap | 0.00 | 0.00 | PASS |

The multiplier error is liabilities divided by equity instead of assets divided by equity.

## Limits

- Only the numbers are checked, not the written comment.
- ROA and ROE use year-end balances rather than averages.

Tests: `python -m unittest -v`
