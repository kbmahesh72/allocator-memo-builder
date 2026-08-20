from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class Evidence:
    id: str
    label: str
    kind: str
    fund_id: str | None
    field: str
    value: Any


def build_evidence_registry(metrics: pd.DataFrame) -> dict[str, Evidence]:
    registry: dict[str, Evidence] = {}
    metric_fields = [
        "annualized_return",
        "annualized_volatility",
        "downside_deviation",
        "max_drawdown",
        "sharpe_ratio",
        "sortino_ratio",
        "calmar_ratio",
        "var_95",
        "cvar_95",
        "hit_rate",
        "latest_12m_return",
        "latest_12m_volatility",
        "tracking_error",
        "information_ratio",
        "up_capture",
        "down_capture",
        "management_fee",
        "incentive_fee",
        "liquidity_months",
        "data_quality_score",
        "benchmark_correlation",
        "benchmark_beta",
        "peer_correlation",
        "mandate_fit_score",
    ]
    source_fields = [
        "firm_name",
        "vehicle_type",
        "strategy",
        "sub_strategy",
        "liquidity_terms",
        "lockup_terms",
        "notice_period_days",
        "gate_terms",
        "fee_terms",
        "aum_millions",
        "inception_date",
        "minimum_investment",
        "benchmark_hint",
        "operational_status",
        "data_source",
        "qualitative_notes",
    ]

    for _, row in metrics.iterrows():
        fund_id = row["fund_id"]
        fund_name = row["fund_name"]
        for field in metric_fields:
            if field in row and pd.notna(row[field]):
                evidence_id = f"metric:{fund_id}:{field}"
                registry[evidence_id] = Evidence(
                    id=evidence_id,
                    label=f"{fund_name} - {field.replace('_', ' ')}",
                    kind="computed_metric",
                    fund_id=fund_id,
                    field=field,
                    value=float(row[field]) if isinstance(row[field], (int, float)) else row[field],
                )
        for field in source_fields:
            value = row.get(field, "")
            if pd.notna(value) and str(value).strip():
                evidence_id = f"source:{fund_id}:{field}"
                registry[evidence_id] = Evidence(
                    id=evidence_id,
                    label=f"{fund_name} - {field.replace('_', ' ')}",
                    kind="source_field",
                    fund_id=fund_id,
                    field=field,
                    value=str(value),
                )
    return registry


def evidence_table(registry: dict[str, Evidence]) -> pd.DataFrame:
    return pd.DataFrame([e.__dict__ for e in registry.values()])


def validate_claim_evidence(claims: list[dict[str, Any]], registry: dict[str, Evidence]) -> list[dict[str, Any]]:
    valid_ids = set(registry)
    validated = []
    for claim in claims:
        evidence_ids = [eid for eid in claim.get("evidence_ids", []) if eid in valid_ids]
        validated.append({**claim, "evidence_ids": evidence_ids})
    return validated


def default_claims_from_metrics(metrics: pd.DataFrame) -> list[dict[str, Any]]:
    claims = []
    shortlist = metrics.head(3)
    for _, row in shortlist.iterrows():
        fund_id = row["fund_id"]
        claims.append(
            {
                "claim": f"{row['fund_name']} ranks highly for the mandate with a fit score of {row['mandate_fit_score']:.1f}.",
                "evidence_ids": [
                    f"metric:{fund_id}:mandate_fit_score",
                    f"metric:{fund_id}:sharpe_ratio",
                    f"metric:{fund_id}:sortino_ratio",
                    f"metric:{fund_id}:max_drawdown",
                    f"metric:{fund_id}:data_quality_score",
                ],
            }
        )
    return claims
