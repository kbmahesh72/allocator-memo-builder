from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from allocator_memo.audit import build_evidence_registry, evidence_table
from allocator_memo.ingestion import normalize_universe
from allocator_memo.llm import generate_memo
from allocator_memo.market_data import fetch_monthly_benchmark_returns
from allocator_memo.metrics import Mandate, compute_summary_metrics


load_dotenv()
st.set_page_config(page_title="Allocator Memo Builder", layout="wide")


PERCENT_FORMATS = {
    "annualized_return": "{:.1%}",
    "annualized_volatility": "{:.1%}",
    "downside_deviation": "{:.1%}",
    "max_drawdown": "{:.1%}",
    "var_95": "{:.1%}",
    "cvar_95": "{:.1%}",
    "hit_rate": "{:.0%}",
    "latest_12m_return": "{:.1%}",
    "latest_12m_volatility": "{:.1%}",
    "tracking_error": "{:.1%}",
    "up_capture": "{:.1%}",
    "down_capture": "{:.1%}",
    "management_fee": "{:.2%}",
    "incentive_fee": "{:.0%}",
}

NUMBER_FORMATS = {
    "sharpe_ratio": "{:.2f}",
    "sortino_ratio": "{:.2f}",
    "calmar_ratio": "{:.2f}",
    "information_ratio": "{:.2f}",
    "benchmark_correlation": "{:.2f}",
    "peer_correlation": "{:.2f}",
    "aum_millions": "{:,.0f}",
    "notice_period_days": "{:.0f}",
    "data_quality_score": "{:.1f}",
    "mandate_fit_score": "{:.1f}",
}


def main() -> None:
    _inject_css()
    _render_header()

    mandate, benchmark_ticker, uploaded_files, use_included, run_button = _render_sidebar()

    if not run_button:
        _render_empty_state()
        return

    try:
        raw = _read_input(uploaded_files, use_included)
        _run_analysis(raw, mandate, benchmark_ticker)
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")


def _run_analysis(raw: pd.DataFrame, mandate: Mandate, benchmark_ticker: str) -> None:
    universe = normalize_universe(raw)
    if universe.returns.empty:
        st.error("No usable return series were detected. Add monthly return columns like 2024-01 or long-format date/return rows.")
        return

    start = universe.returns["date"].min() - pd.DateOffset(months=1)
    end = universe.returns["date"].max()
    benchmark = fetch_monthly_benchmark_returns(benchmark_ticker, start=start, end=end)
    metrics = compute_summary_metrics(universe.funds, universe.returns, benchmark.returns, mandate)
    memo = generate_memo(metrics, mandate, benchmark.ticker)

    if benchmark.warning:
        st.warning(benchmark.warning)
    if not memo.used_llm:
        message = memo.error_message or "Set OPENAI_API_KEY to generate the memo with a real LLM."
        st.warning(f"LLM API was not used for this run: {message}")

    _render_dashboard(metrics, universe.issues, benchmark.ticker)

    tabs = st.tabs(["Shortlist", "Validation", "IC Memo", "Audit Trail"])
    with tabs[0]:
        _render_shortlist(metrics, benchmark.ticker)
    with tabs[1]:
        _render_validation(universe.issues, universe.funds, universe.returns)
    with tabs[2]:
        _render_memo(memo.memo_markdown)
    with tabs[3]:
        _render_audit(metrics, memo.claims)


def _render_sidebar():
    with st.sidebar:
        st.markdown("### Mandate")
        liquidity_requirement = st.selectbox("Liquidity requirement", ["Monthly", "Quarterly", "Semi-Annual", "Annual"], index=1)
        target_volatility = st.slider("Target annual volatility", 0.02, 0.30, 0.10, 0.01)
        max_drawdown_tolerance = st.slider("Max drawdown tolerance", 0.02, 0.40, 0.15, 0.01)
        strategy_preferences = _split_terms(st.text_input("Preferred strategies", "Long/Short, Market Neutral, Multi Strategy"))
        strategy_exclusions = _split_terms(st.text_input("Excluded strategies", "Crypto"))
        risk_free_rate = st.number_input("Risk-free rate", min_value=0.0, max_value=0.1, value=0.02, step=0.005)
        benchmark_ticker = st.text_input("Benchmark ticker", "SPY").strip().upper() or "SPY"

        st.markdown("### Fund Universe")
        uploaded_files = st.file_uploader("Upload CSV", type=["csv"], accept_multiple_files=True)
        use_included = st.toggle("Use institutional stress-test dataset", value=not uploaded_files)
        run_button = st.button("Build IC Memo", type="primary", use_container_width=True)

    mandate = Mandate(
        liquidity_requirement=liquidity_requirement,
        target_volatility=target_volatility,
        max_drawdown_tolerance=max_drawdown_tolerance,
        strategy_preferences=strategy_preferences,
        strategy_exclusions=strategy_exclusions,
        risk_free_rate=risk_free_rate,
    )
    return mandate, benchmark_ticker, uploaded_files, use_included, run_button


def _render_header() -> None:
    st.markdown(
        """
        <section class="app-header">
          <div>
            <p class="eyebrow">Allocator workflow</p>
            <h1>IC Memo Builder</h1>
            <p class="lede">Transform a messy manager universe into a mandate-ranked shortlist, allocator metrics, an IC draft, and claim-level audit evidence.</p>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _render_empty_state() -> None:
    col1, col2, col3 = st.columns(3)
    with col1:
        _workflow_card("1", "Ingest", "Upload CSVs or use the institutional stress-test universe.")
    with col2:
        _workflow_card("2", "Analyze", "Normalize, validate, fetch benchmark returns, and compute allocator metrics.")
    with col3:
        _workflow_card("3", "Draft", "Generate a ranked shortlist and IC memo with auditable claims.")


def _render_dashboard(metrics: pd.DataFrame, issues, benchmark_ticker: str) -> None:
    top = metrics.iloc[0]
    warning_count = sum(1 for issue in issues if issue.severity == "warning")
    error_count = sum(1 for issue in issues if issue.severity == "error")

    st.markdown("### Investment Snapshot")
    c1, c2, c3, c4 = st.columns(4)
    _metric_card(c1, "Top-ranked fund", str(top["fund_name"]), f"Fit score {top['mandate_fit_score']:.1f}")
    _metric_card(c2, "Universe", f"{len(metrics)} funds", f"{int(metrics['months'].sum())} fund-months")
    _metric_card(c3, "Benchmark", benchmark_ticker, f"{metrics['benchmark_correlation'].notna().sum()} matched funds")
    _metric_card(c4, "Data checks", f"{warning_count} warnings", f"{error_count} errors")


def _render_shortlist(metrics: pd.DataFrame, benchmark_ticker: str) -> None:
    st.markdown("### Ranked Shortlist")
    top_funds = metrics.head(3)
    cols = st.columns(3)
    for col, (_, row) in zip(cols, top_funds.iterrows()):
        with col:
            st.markdown(
                f"""
                <div class="fund-card">
                  <p class="rank">Rank {len([*top_funds.index[top_funds.index <= row.name]])}</p>
                  <h3>{row['fund_name']}</h3>
                  <p>{row.get('strategy', '')} | {row.get('liquidity_terms', '')}</p>
                  <div class="fund-grid">
                    <span>Fit</span><strong>{row['mandate_fit_score']:.1f}</strong>
                    <span>Sharpe</span><strong>{row['sharpe_ratio']:.2f}</strong>
                    <span>Max DD</span><strong>{row['max_drawdown']:.1%}</strong>
                    <span>Quality</span><strong>{row['data_quality_score']:.1f}</strong>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Allocator Metrics")
    display_cols = [
        "fund_name",
        "firm_name",
        "strategy",
        "mandate_fit_score",
        "data_quality_score",
        "annualized_return",
        "annualized_volatility",
        "max_drawdown",
        "sharpe_ratio",
        "sortino_ratio",
        "var_95",
        "cvar_95",
        "hit_rate",
        "tracking_error",
        "information_ratio",
        "benchmark_correlation",
        "aum_millions",
        "liquidity_terms",
        "fee_terms",
        "operational_status",
    ]
    st.dataframe(
        metrics[[c for c in display_cols if c in metrics.columns]].style.format({**PERCENT_FORMATS, **NUMBER_FORMATS}),
        use_container_width=True,
        hide_index=True,
        height=430,
    )

    chart_frame = metrics.head(12).copy()
    fig = px.scatter(
        chart_frame,
        x="annualized_volatility",
        y="annualized_return",
        size="mandate_fit_score",
        color="strategy",
        hover_name="fund_name",
        labels={
            "annualized_volatility": "Annualized volatility",
            "annualized_return": "Annualized return",
            "mandate_fit_score": "Mandate fit",
        },
        title=f"Risk / Return Profile vs {benchmark_ticker}",
        template="plotly_white",
    )
    fig.update_layout(height=460, legend_title_text="", margin=dict(l=10, r=10, t=60, b=10))
    st.plotly_chart(fig, use_container_width=True)


def _render_validation(issues, funds: pd.DataFrame, returns: pd.DataFrame) -> None:
    st.markdown("### Dataset Validation")
    col1, col2, col3 = st.columns(3)
    _metric_card(col1, "Funds parsed", str(len(funds)), "after entity consolidation")
    _metric_card(col2, "Return observations", str(len(returns)), "after duplicate handling")
    _metric_card(col3, "Date range", f"{returns['date'].min().date()} to {returns['date'].max().date()}", "monthly periods")

    if not issues:
        st.success("No validation issues detected.")
        return
    frame = pd.DataFrame([issue.__dict__ for issue in issues])
    st.dataframe(frame, use_container_width=True, hide_index=True, height=320)


def _render_memo(memo_markdown: str) -> None:
    st.markdown("### IC Draft")
    st.markdown(memo_markdown)
    st.download_button("Download memo.md", memo_markdown, file_name="allocator_ic_memo.md", mime="text/markdown")


def _render_audit(metrics: pd.DataFrame, claims: list[dict]) -> None:
    st.markdown("### Claim-Level Audit")
    registry = build_evidence_registry(metrics)
    for index, claim in enumerate(claims, start=1):
        with st.expander(f"Claim {index}: {claim['claim']}", expanded=index <= 3):
            evidence_ids = claim.get("evidence_ids", [])
            if not evidence_ids:
                st.warning("No valid evidence IDs attached to this claim.")
                continue
            rows = [registry[eid].__dict__ for eid in evidence_ids if eid in registry]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("Evidence registry"):
        st.dataframe(evidence_table(registry), use_container_width=True, hide_index=True, height=420)


def _metric_card(column, label: str, value: str, caption: str) -> None:
    with column:
        st.markdown(
            f"""
            <div class="metric-card">
              <p>{label}</p>
              <h2>{value}</h2>
              <span>{caption}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _workflow_card(step: str, title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="workflow-card">
          <span>{step}</span>
          <h3>{title}</h3>
          <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _read_input(uploaded_files, use_included: bool) -> pd.DataFrame:
    if use_included or not uploaded_files:
        return pd.read_csv(Path(__file__).parent / "data" / "institutional_messy_fund_universe.csv")
    frames = []
    for uploaded in uploaded_files:
        frame = pd.read_csv(uploaded)
        frame["source_file"] = uploaded.name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _split_terms(text: str) -> list[str]:
    return [term.strip() for term in text.split(",") if term.strip()]


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }
        .app-header {
            background: linear-gradient(135deg, #10243e 0%, #2457c5 52%, #1f8a70 100%);
            color: white;
            border-radius: 8px;
            padding: 30px 34px;
            margin-bottom: 22px;
            border: 1px solid rgba(255,255,255,0.16);
        }
        .app-header h1 {
            margin: 0;
            font-size: 42px;
            line-height: 1.05;
            letter-spacing: 0;
        }
        .eyebrow {
            text-transform: uppercase;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0;
            color: #c9f2e8;
            margin-bottom: 8px;
        }
        .lede {
            max-width: 820px;
            margin-top: 12px;
            font-size: 17px;
            line-height: 1.5;
            color: #eef6ff;
        }
        .metric-card, .workflow-card, .fund-card {
            background: #ffffff;
            border: 1px solid #dfe5ee;
            border-radius: 8px;
            padding: 18px;
            box-shadow: 0 8px 22px rgba(18, 32, 52, 0.06);
            min-height: 128px;
        }
        .metric-card p, .workflow-card p, .fund-card p {
            margin: 0;
            color: #56657a;
            font-size: 13px;
            line-height: 1.45;
        }
        .metric-card h2 {
            margin: 8px 0 6px 0;
            font-size: 26px;
            color: #142033;
            letter-spacing: 0;
        }
        .metric-card span, .workflow-card span {
            color: #2457c5;
            font-weight: 700;
            font-size: 12px;
        }
        .workflow-card h3, .fund-card h3 {
            margin: 8px 0;
            color: #142033;
            font-size: 20px;
            letter-spacing: 0;
        }
        .rank {
            color: #2457c5 !important;
            font-weight: 700;
            text-transform: uppercase;
        }
        .fund-grid {
            display: grid;
            grid-template-columns: 1fr auto;
            gap: 8px 12px;
            margin-top: 14px;
            font-size: 13px;
        }
        .fund-grid span {
            color: #56657a;
        }
        .fund-grid strong {
            color: #142033;
        }
        div[data-testid="stSidebar"] {
            background: #f6f8fb;
            border-right: 1px solid #dfe5ee;
        }
        div[data-testid="stTabs"] button p {
            font-weight: 650;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
