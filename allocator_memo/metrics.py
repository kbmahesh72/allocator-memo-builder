from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd


TRADING_MONTHS = 12


@dataclass(frozen=True)
class Mandate:
    liquidity_requirement: str
    target_volatility: float
    max_drawdown_tolerance: float
    strategy_preferences: list[str]
    strategy_exclusions: list[str]
    risk_free_rate: float = 0.02


def compute_summary_metrics(
    funds: pd.DataFrame,
    returns: pd.DataFrame,
    benchmark_returns: pd.DataFrame | None = None,
    mandate: Mandate | None = None,
) -> pd.DataFrame:
    benchmark_series = None
    if benchmark_returns is not None and not benchmark_returns.empty:
        benchmark_series = benchmark_returns.set_index("date")["return"].sort_index()

    rows = []
    for fund_id, fund_returns in returns.groupby("fund_id"):
        series = fund_returns.set_index("date")["return"].sort_index().dropna()
        row = {
            "fund_id": fund_id,
            "months": int(series.size),
            "start_date": series.index.min().date().isoformat() if not series.empty else "",
            "end_date": series.index.max().date().isoformat() if not series.empty else "",
            "cumulative_return": cumulative_return(series),
            "annualized_return": annualized_return(series),
            "annualized_volatility": annualized_volatility(series),
            "downside_deviation": downside_deviation(series),
            "max_drawdown": max_drawdown(series),
            "sharpe_ratio": sharpe_ratio(series, mandate.risk_free_rate if mandate else 0.02),
            "sortino_ratio": sortino_ratio(series, mandate.risk_free_rate if mandate else 0.02),
            "calmar_ratio": calmar_ratio(series),
            "var_95": value_at_risk(series, 0.05),
            "cvar_95": conditional_value_at_risk(series, 0.05),
            "hit_rate": hit_rate(series),
            "positive_months": int((series > 0).sum()),
            "negative_months": int((series < 0).sum()),
            "latest_12m_return": rolling_compounded_return(series, 12),
            "latest_12m_volatility": rolling_annualized_volatility(series, 12),
            "drawdown_duration_months": drawdown_duration_months(series),
            "best_month": series.max() if not series.empty else np.nan,
            "worst_month": series.min() if not series.empty else np.nan,
        }
        if benchmark_series is not None:
            aligned = pd.concat([series, benchmark_series], axis=1, join="inner")
            aligned.columns = ["fund", "benchmark"]
            row["benchmark_correlation"] = aligned["fund"].corr(aligned["benchmark"]) if len(aligned) > 2 else np.nan
            row["benchmark_beta"] = beta(aligned["fund"], aligned["benchmark"]) if len(aligned) > 2 else np.nan
            row["tracking_error"] = annualized_volatility(aligned["fund"] - aligned["benchmark"]) if len(aligned) > 2 else np.nan
            row["information_ratio"] = information_ratio(aligned["fund"], aligned["benchmark"]) if len(aligned) > 2 else np.nan
            row["up_capture"] = capture_ratio(aligned["fund"], aligned["benchmark"], upside=True) if len(aligned) > 2 else np.nan
            row["down_capture"] = capture_ratio(aligned["fund"], aligned["benchmark"], upside=False) if len(aligned) > 2 else np.nan
            row["excess_annualized_return"] = row["annualized_return"] - annualized_return(aligned["benchmark"]) if len(aligned) > 2 else np.nan
        rows.append(row)

    metrics = pd.DataFrame(rows).merge(funds, on="fund_id", how="left")
    metrics["management_fee"] = metrics["fee_terms"].map(lambda value: parse_fee_terms(value)[0])
    metrics["incentive_fee"] = metrics["fee_terms"].map(lambda value: parse_fee_terms(value)[1])
    metrics["liquidity_months"] = metrics["liquidity_terms"].map(parse_liquidity_months)
    peer_corr = _average_peer_correlation(returns)
    metrics["peer_correlation"] = metrics["fund_id"].map(peer_corr)
    metrics["data_quality_score"] = metrics.apply(data_quality_score, axis=1)
    metrics["mandate_fit_score"] = metrics.apply(lambda row: mandate_fit_score(row, mandate), axis=1) if mandate else 0.0
    return metrics.sort_values(["mandate_fit_score", "sharpe_ratio", "annualized_return"], ascending=False).reset_index(drop=True)


def cumulative_return(monthly_returns: pd.Series) -> float:
    return float((1 + monthly_returns.dropna()).prod() - 1)


def annualized_return(monthly_returns: pd.Series) -> float:
    series = monthly_returns.dropna()
    if series.empty:
        return np.nan
    return float((1 + series).prod() ** (TRADING_MONTHS / len(series)) - 1)


def annualized_volatility(monthly_returns: pd.Series) -> float:
    series = monthly_returns.dropna()
    if len(series) < 2:
        return np.nan
    return float(series.std(ddof=1) * np.sqrt(TRADING_MONTHS))


def sharpe_ratio(monthly_returns: pd.Series, annual_risk_free_rate: float = 0.02) -> float:
    ann_vol = annualized_volatility(monthly_returns)
    if not ann_vol or np.isnan(ann_vol):
        return np.nan
    return float((annualized_return(monthly_returns) - annual_risk_free_rate) / ann_vol)


def downside_deviation(monthly_returns: pd.Series, annual_minimum_acceptable_return: float = 0.0) -> float:
    series = monthly_returns.dropna()
    if len(series) < 2:
        return np.nan
    monthly_mar = (1 + annual_minimum_acceptable_return) ** (1 / TRADING_MONTHS) - 1
    downside = np.minimum(series - monthly_mar, 0)
    return float(np.sqrt((downside**2).mean()) * np.sqrt(TRADING_MONTHS))


def sortino_ratio(monthly_returns: pd.Series, annual_risk_free_rate: float = 0.02) -> float:
    downside = downside_deviation(monthly_returns, annual_risk_free_rate)
    if not downside or np.isnan(downside):
        return np.nan
    return float((annualized_return(monthly_returns) - annual_risk_free_rate) / downside)


def calmar_ratio(monthly_returns: pd.Series) -> float:
    drawdown = abs(max_drawdown(monthly_returns))
    if not drawdown or np.isnan(drawdown):
        return np.nan
    return float(annualized_return(monthly_returns) / drawdown)


def value_at_risk(monthly_returns: pd.Series, percentile: float = 0.05) -> float:
    series = monthly_returns.dropna()
    if series.empty:
        return np.nan
    return float(series.quantile(percentile))


def conditional_value_at_risk(monthly_returns: pd.Series, percentile: float = 0.05) -> float:
    series = monthly_returns.dropna()
    if series.empty:
        return np.nan
    threshold = value_at_risk(series, percentile)
    tail = series[series <= threshold]
    return float(tail.mean()) if not tail.empty else np.nan


def hit_rate(monthly_returns: pd.Series) -> float:
    series = monthly_returns.dropna()
    if series.empty:
        return np.nan
    return float((series > 0).mean())


def rolling_compounded_return(monthly_returns: pd.Series, window: int) -> float:
    series = monthly_returns.dropna()
    if len(series) < window:
        return np.nan
    return float((1 + series.tail(window)).prod() - 1)


def rolling_annualized_volatility(monthly_returns: pd.Series, window: int) -> float:
    series = monthly_returns.dropna()
    if len(series) < window:
        return np.nan
    return annualized_volatility(series.tail(window))


def drawdown_duration_months(monthly_returns: pd.Series) -> int:
    series = monthly_returns.dropna()
    if series.empty:
        return 0
    wealth = (1 + series).cumprod()
    underwater = wealth < wealth.cummax()
    max_duration = duration = 0
    for is_underwater in underwater:
        duration = duration + 1 if is_underwater else 0
        max_duration = max(max_duration, duration)
    return int(max_duration)


def max_drawdown(monthly_returns: pd.Series) -> float:
    series = monthly_returns.dropna()
    if series.empty:
        return np.nan
    wealth = (1 + series).cumprod()
    peak = wealth.cummax()
    drawdowns = wealth / peak - 1
    return float(drawdowns.min())


def beta(fund_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    aligned = pd.concat([fund_returns, benchmark_returns], axis=1, join="inner").dropna()
    aligned.columns = ["fund", "benchmark"]
    variance = aligned["benchmark"].var(ddof=1)
    if variance == 0 or np.isnan(variance):
        return np.nan
    return float(aligned["fund"].cov(aligned["benchmark"]) / variance)


def information_ratio(fund_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    aligned = pd.concat([fund_returns, benchmark_returns], axis=1, join="inner").dropna()
    aligned.columns = ["fund", "benchmark"]
    if len(aligned) < 3:
        return np.nan
    active = aligned["fund"] - aligned["benchmark"]
    te = annualized_volatility(active)
    if not te or np.isnan(te):
        return np.nan
    return float(annualized_return(active) / te)


def capture_ratio(fund_returns: pd.Series, benchmark_returns: pd.Series, upside: bool) -> float:
    aligned = pd.concat([fund_returns, benchmark_returns], axis=1, join="inner").dropna()
    aligned.columns = ["fund", "benchmark"]
    subset = aligned[aligned["benchmark"] > 0] if upside else aligned[aligned["benchmark"] < 0]
    if subset.empty:
        return np.nan
    benchmark_return = cumulative_return(subset["benchmark"])
    if benchmark_return == 0 or np.isnan(benchmark_return):
        return np.nan
    return float(cumulative_return(subset["fund"]) / benchmark_return)


def parse_fee_terms(value: object) -> tuple[float, float]:
    text = str(value or "").lower()
    numbers = [float(match) / 100 for match in re.findall(r"(\d+(?:\.\d+)?)\s*%", text)]
    if len(numbers) >= 2:
        return numbers[0], numbers[1]
    shorthand = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text)
    if shorthand:
        return float(shorthand.group(1)) / 100, float(shorthand.group(2)) / 100
    return (numbers[0], np.nan) if numbers else (np.nan, np.nan)


def parse_liquidity_months(value: object) -> float:
    text = str(value or "").lower()
    if "daily" in text:
        return 0.03
    if "monthly" in text:
        return 1.0
    if "quarter" in text:
        return 3.0
    if "semi" in text:
        return 6.0
    if "annual" in text or "year" in text:
        return 12.0
    return np.nan


def data_quality_score(row: pd.Series) -> float:
    score = 100.0
    months = row.get("months", 0)
    if months < 12:
        score -= 25
    elif months < 24:
        score -= 10
    for field in ["strategy", "liquidity_terms", "fee_terms", "aum_millions", "operational_status"]:
        value = row.get(field)
        if pd.isna(value) or str(value).strip() == "":
            score -= 8
    if abs(row.get("worst_month", 0) or 0) > 0.20 or abs(row.get("best_month", 0) or 0) > 0.20:
        score -= 10
    if str(row.get("operational_status", "")).lower() in {"watchlist", "restricted", "redeem", "hold"}:
        score -= 12
    return float(round(max(0, min(100, score)), 1))


def mandate_fit_score(row: pd.Series, mandate: Mandate | None) -> float:
    if mandate is None:
        return 0.0

    score = 35.0
    vol = row.get("annualized_volatility", np.nan)
    dd = row.get("max_drawdown", np.nan)
    sharpe = row.get("sharpe_ratio", np.nan)
    sortino = row.get("sortino_ratio", np.nan)
    quality = row.get("data_quality_score", np.nan)
    liquidity_months = row.get("liquidity_months", np.nan)
    strategy = str(row.get("strategy", "")).lower()
    liquidity = str(row.get("liquidity_terms", "")).lower()

    if not np.isnan(vol):
        score += max(0, 15 - abs(vol - mandate.target_volatility) * 80)
        if vol > mandate.target_volatility * 1.25:
            score -= 15
    if not np.isnan(dd):
        score += 15 if abs(dd) <= mandate.max_drawdown_tolerance else -20
    if not np.isnan(sharpe):
        score += min(max(sharpe * 7, -10), 15)
    if not np.isnan(sortino):
        score += min(max(sortino * 2, -6), 8)
    if not np.isnan(quality):
        score += (quality - 70) / 8
    if any(pref.lower() in strategy for pref in mandate.strategy_preferences):
        score += 8
    if any(excl.lower() in strategy for excl in mandate.strategy_exclusions):
        score -= 40
    if mandate.liquidity_requirement and mandate.liquidity_requirement.lower() in liquidity:
        score += 8
    if not np.isnan(liquidity_months):
        required_months = parse_liquidity_months(mandate.liquidity_requirement)
        if not np.isnan(required_months) and liquidity_months > required_months:
            score -= min(20, (liquidity_months - required_months) * 3)

    return float(round(max(0, min(100, score)), 1))


def _average_peer_correlation(returns: pd.DataFrame) -> pd.Series:
    pivot = returns.pivot_table(index="date", columns="fund_id", values="return")
    if pivot.shape[1] < 2:
        return pd.Series(dtype=float)
    corr = pivot.corr()
    averages = corr.where(~np.eye(corr.shape[0], dtype=bool)).mean(axis=1)
    return averages
