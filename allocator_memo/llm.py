from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from allocator_memo.audit import build_evidence_registry, default_claims_from_metrics, validate_claim_evidence
from allocator_memo.metrics import Mandate


@dataclass(frozen=True)
class MemoResult:
    memo_markdown: str
    shortlist: list[dict[str, Any]]
    claims: list[dict[str, Any]]
    used_llm: bool
    model: str
    error_message: str | None = None


def generate_memo(metrics: pd.DataFrame, mandate: Mandate, benchmark_ticker: str) -> MemoResult:
    load_dotenv()
    evidence_registry = build_evidence_registry(metrics)
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    if not os.getenv("OPENAI_API_KEY"):
        demo = _deterministic_demo_memo(metrics, mandate, benchmark_ticker, model)
        return MemoResult(
            memo_markdown=demo.memo_markdown,
            shortlist=demo.shortlist,
            claims=demo.claims,
            used_llm=False,
            model=model,
            error_message="OPENAI_API_KEY is not set.",
        )

    try:
        from openai import OpenAI

        client = OpenAI()
        prompt = _build_prompt(metrics, mandate, benchmark_ticker, evidence_registry)
        schema = _response_schema()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are an allocator's investment committee memo assistant. Ground every claim in supplied evidence IDs. Do not invent data.",
                },
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_schema", "json_schema": schema},
            temperature=0.2,
        )
        payload = json.loads(response.choices[0].message.content)
        claims = validate_claim_evidence(payload.get("claims", []), evidence_registry)
        return MemoResult(
            memo_markdown=payload["memo_markdown"],
            shortlist=payload.get("shortlist", []),
            claims=claims,
            used_llm=True,
            model=model,
        )
    except Exception as exc:
        demo = _deterministic_demo_memo(metrics, mandate, benchmark_ticker, model)
        return MemoResult(
            memo_markdown=demo.memo_markdown
            + f"\n\n> LLM generation failed, so this local draft was produced for demo continuity. Error: `{exc}`",
            shortlist=demo.shortlist,
            claims=demo.claims,
            used_llm=False,
            model=model,
            error_message=str(exc),
        )


def _build_prompt(metrics: pd.DataFrame, mandate: Mandate, benchmark_ticker: str, evidence_registry: dict[str, Any]) -> str:
    compact_metrics = metrics.head(8).round(4).to_dict(orient="records")
    evidence = {eid: evidence.__dict__ for eid, evidence in evidence_registry.items()}
    return json.dumps(
        {
            "task": "Create a ranked shortlist and a 1-2 page investment committee memo for an allocator.",
            "mandate": mandate.__dict__,
            "benchmark_ticker": benchmark_ticker,
            "fund_metrics": compact_metrics,
            "available_evidence_ids": evidence,
            "requirements": [
                "Recommend 2-3 funds only.",
                "Include summary, recommendation, key risks, and data appendix.",
                "Use institutional allocator language and discuss data quality, liquidity, fees, downside risk, and benchmark-relative behavior where evidence is available.",
                "Every factual claim must cite at least one available evidence_id in the claims array.",
                "Mention data limitations where validation or short histories affect confidence.",
            ],
        },
        default=str,
    )


def _response_schema() -> dict[str, Any]:
    return {
        "name": "allocator_memo",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "memo_markdown": {"type": "string"},
                "shortlist": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "rank": {"type": "integer"},
                            "fund_name": {"type": "string"},
                            "rationale": {"type": "string"},
                        },
                        "required": ["rank", "fund_name", "rationale"],
                    },
                },
                "claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "claim": {"type": "string"},
                            "evidence_ids": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["claim", "evidence_ids"],
                    },
                },
            },
            "required": ["memo_markdown", "shortlist", "claims"],
        },
    }


def _deterministic_demo_memo(metrics: pd.DataFrame, mandate: Mandate, benchmark_ticker: str, model: str) -> MemoResult:
    shortlist_frame = metrics.head(3)
    shortlist = [
        {
            "rank": i + 1,
            "fund_name": row["fund_name"],
            "rationale": f"Fit score {row['mandate_fit_score']:.1f}, Sharpe {row['sharpe_ratio']:.2f}, max drawdown {row['max_drawdown']:.1%}.",
        }
        for i, (_, row) in enumerate(shortlist_frame.iterrows())
    ]
    names = ", ".join(item["fund_name"] for item in shortlist)
    memo = f"""# Investment Committee Draft

## Summary
The highest-ranked funds for the stated mandate are {names}. The ranking prioritizes mandate fit, risk-adjusted returns, drawdown discipline, and comparison against {benchmark_ticker}.

## Recommendation
Advance the top two funds to deeper diligence. Review liquidity and fee terms before allocation sizing, with particular attention to whether the mandate's liquidity requirement of "{mandate.liquidity_requirement}" is operationally achievable.

## Key Risks
- Return histories may have inconsistent start and end dates, so peer comparisons should be interpreted with date coverage in mind.
- Qualitative notes are useful for screening but should be confirmed against manager materials.
- Benchmark correlation is descriptive, not a forecast of future downside behavior.

## Data Appendix
The dashboard contains computed annualized return, volatility, downside deviation, Sharpe, Sortino, Calmar, max drawdown, drawdown duration, VaR, CVaR, hit rate, rolling metrics, benchmark-relative metrics, fee/liquidity parsing, data quality score, and mandate fit score for each uploaded fund.
"""
    return MemoResult(
        memo_markdown=memo,
        shortlist=shortlist,
        claims=default_claims_from_metrics(metrics),
        used_llm=False,
        model=model,
        error_message=None,
    )
