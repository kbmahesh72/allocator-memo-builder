from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class BenchmarkResult:
    ticker: str
    returns: pd.DataFrame
    warning: str | None = None


def fetch_monthly_benchmark_returns(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> BenchmarkResult:
    ticker = ticker.strip().upper() or "SPY"
    try:
        raw = yf.download(ticker, start=start, end=end + pd.offsets.MonthEnd(1), progress=False, auto_adjust=True)
    except Exception as exc:
        return BenchmarkResult(ticker=ticker, returns=pd.DataFrame(columns=["date", "return"]), warning=f"Benchmark API request failed: {exc}")

    if raw.empty:
        return BenchmarkResult(ticker=ticker, returns=pd.DataFrame(columns=["date", "return"]), warning=f"No benchmark data returned for {ticker}.")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    if "Close" not in raw.columns:
        return BenchmarkResult(ticker=ticker, returns=pd.DataFrame(columns=["date", "return"]), warning=f"Benchmark data for {ticker} did not include close prices.")

    monthly_prices = raw["Close"].resample("ME").last().dropna()
    monthly_returns = monthly_prices.pct_change().dropna()
    frame = monthly_returns.rename("return").reset_index().rename(columns={"Date": "date"})
    frame["date"] = pd.to_datetime(frame["date"]).dt.to_period("M").dt.to_timestamp("M")
    return BenchmarkResult(ticker=ticker, returns=frame[["date", "return"]])
