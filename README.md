# Allocator Memo Builder

A Streamlit web application that turns a messy fund universe CSV into an auditable investment committee memo.

The product goal is simple: an allocator uploads manager data, enters mandate constraints, pulls live benchmark data, computes allocator-grade metrics, and receives a memo draft whose claims link back to either computed metrics or uploaded source fields.

## Why This Design

The LLM is used as a drafting and synthesis layer, not as the source of truth. Fund normalization, validation, benchmark fetching, and performance metrics are deterministic Python code. The memo receives a compact evidence registry and must cite evidence IDs for factual claims. The audit tab lets a reviewer inspect those links claim by claim.

## Requirements Covered

- Upload one or more fund universe CSV files.
- Normalize messy column names such as `Manager Name`, `Firm`, `Vehicle Type`, `Liquidity`, `Fees`, `AUM $MM`, `Ops Status`, and monthly columns like `2025-01`.
- Preserve institutional allocator metadata including firm, vehicle, sub-strategy, lockup, notice period, gates, AUM, inception date, minimum investment, benchmark hint, operating status, data source, and qualitative notes.
- Validate missing metadata, duplicate return observations, short return histories, inconsistent date ranges, missing monthly observations, return outliers, stale/private marks, and watchlist/restricted operating statuses.
- Pull live benchmark prices from Yahoo Finance via `yfinance`.
- Compute annualized return, annualized volatility, downside deviation, Sharpe, Sortino, Calmar, max drawdown, drawdown duration, VaR, CVaR, hit rate, rolling 12-month return/volatility, benchmark correlation, beta, tracking error, information ratio, up/down capture, peer correlation, parsed fees, liquidity months, data quality score, and mandate fit score.
- Generate a ranked shortlist and IC-style memo using an LLM when `OPENAI_API_KEY` is set.
- Provide an audit view where memo claims link to computed metrics or source fields.

## Tech Stack

- Streamlit for the web application.
- pandas and numpy for normalization and allocator analytics.
- yfinance for public market benchmark data.
- OpenAI API for memo generation.
- pytest for core ingestion and metric tests.

## Setup

```powershell
cd C:\Users\kbmah\PycharmProjects\allocator-memo-builder
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set:

```text
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4o-mini
```

The app still runs without an API key using a deterministic local draft, but the take-home requirement expects real LLM integration, so use an OpenAI key for the final demo.

## Run

```powershell
streamlit run app.py
```

Open the local Streamlit URL shown in the terminal.

For a reviewer demo, keep `Use institutional stress-test dataset` enabled and click `Build IC Memo`.

## Test

```powershell
python -m pytest -q
```

## Expected CSV Shape

The parser supports wide monthly return files:

```csv
Manager Name,Asset Class,Liquidity,Fees,Notes,2025-01,2025-02
Alpha Fund,Market Neutral,Monthly,1/10,Steady alpha,0.8%,0.6%
```

It also supports long-format return files when columns include fund name, date, and return.

The included `data/institutional_messy_fund_universe.csv` intentionally includes duplicate manager rows, missing liquidity/fee fields, outlier months, stale private-credit marks, short track records, watchlist statuses, mixed decimal/percentage return formats, AUM units, gates, lockups, and notice periods.

## Architecture

```text
CSV Upload
  -> allocator_memo.ingestion
  -> normalized funds + monthly returns + validation issues
  -> allocator_memo.market_data
  -> benchmark monthly returns from Yahoo Finance
  -> allocator_memo.metrics
  -> allocator-grade metrics + mandate fit score
  -> allocator_memo.audit
  -> evidence registry
  -> allocator_memo.llm
  -> ranked shortlist + IC memo + evidence-linked claims
  -> Streamlit dashboard + IC memo + evidence-linked audit
```

## Product Notes

This version is built as an institutional-quality take-home vertical slice. Production hardening would add authenticated users, immutable dataset versioning, approval workflows, queued ingestion jobs, vendor data entitlements, strategy-aware benchmark mapping, and formal model/prompt evaluations.
