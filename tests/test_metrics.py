import pandas as pd

from allocator_memo.metrics import (
    Mandate,
    annualized_volatility,
    compute_summary_metrics,
    conditional_value_at_risk,
    hit_rate,
    max_drawdown,
    parse_fee_terms,
    parse_liquidity_months,
    sharpe_ratio,
    sortino_ratio,
    value_at_risk,
)


def test_metrics_compute_allocator_values():
    returns = pd.Series([0.02, -0.01, 0.03, -0.02, 0.01, 0.015])

    assert annualized_volatility(returns) > 0
    assert max_drawdown(returns) < 0
    assert sharpe_ratio(returns, 0.02) > -5
    assert sortino_ratio(returns, 0.02) > -5
    assert value_at_risk(returns, 0.05) <= 0.02
    assert conditional_value_at_risk(returns, 0.05) <= value_at_risk(returns, 0.05)
    assert hit_rate(returns) == 4 / 6


def test_fee_and_liquidity_parsers_support_allocator_terms():
    assert parse_fee_terms("1.5% management / 15% incentive") == (0.015, 0.15)
    assert parse_fee_terms("1/10") == (0.01, 0.10)
    assert parse_liquidity_months("Quarterly with 45 days notice") == 3.0


def test_compute_summary_metrics_ranks_by_mandate_fit():
    funds = pd.DataFrame(
        {
            "fund_id": ["alpha", "beta"],
            "fund_name": ["Alpha", "Beta"],
            "strategy": ["Market Neutral", "Crypto"],
            "liquidity_terms": ["Monthly", "Monthly"],
            "fee_terms": ["1/10", "2/20"],
            "aum_millions": [100, 100],
            "operational_status": ["Approved", "Approved"],
            "qualitative_notes": ["steady", "volatile"],
            "source_file": ["x.csv", "x.csv"],
        }
    )
    dates = pd.date_range("2024-01-31", periods=12, freq="ME")
    returns = pd.DataFrame(
        {
            "fund_id": ["alpha"] * 12 + ["beta"] * 12,
            "fund_name": ["Alpha"] * 12 + ["Beta"] * 12,
            "date": list(dates) * 2,
            "return": [0.006] * 12 + [0.02, -0.08, 0.05, -0.10, 0.04, 0.03, -0.12, 0.08, 0.01, -0.04, 0.07, -0.02],
        }
    )
    mandate = Mandate("Monthly", 0.08, 0.12, ["Market Neutral"], ["Crypto"])

    metrics = compute_summary_metrics(funds, returns, mandate=mandate)

    assert metrics.iloc[0]["fund_name"] == "Alpha"
    assert metrics.iloc[0]["mandate_fit_score"] > metrics.iloc[1]["mandate_fit_score"]
