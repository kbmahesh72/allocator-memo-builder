from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


CANONICAL_ALIASES = {
    "fund_name": ["fund", "fund name", "manager", "manager name", "name"],
    "firm_name": ["firm", "firm name", "asset manager", "investment manager", "management company"],
    "vehicle_type": ["vehicle", "vehicle type", "structure", "fund structure"],
    "strategy": ["strategy", "asset class", "category"],
    "sub_strategy": ["sub strategy", "substrategy", "sub-strategy"],
    "liquidity_terms": ["liquidity", "liquidity terms", "redemption", "redemption terms"],
    "lockup_terms": ["lockup", "lock-up", "lockup terms", "initial lock"],
    "notice_period_days": ["notice", "notice days", "redemption notice", "notice period"],
    "gate_terms": ["gate", "gates", "gate terms", "redemption gate"],
    "fee_terms": ["fees", "fee terms", "management fee", "incentive fee"],
    "aum_millions": ["aum", "aum mm", "aum $mm", "strategy aum", "fund aum"],
    "inception_date": ["inception", "inception date", "launch date"],
    "minimum_investment": ["minimum investment", "min investment", "minimum ticket"],
    "benchmark_hint": ["benchmark", "benchmark hint", "preferred benchmark", "index"],
    "operational_status": ["ops status", "operational status", "status", "watchlist status"],
    "data_source": ["data source", "source", "source system"],
    "qualitative_notes": ["notes", "qualitative notes", "commentary", "comments", "memo notes"],
    "fund_id": ["fund id", "fund identifier", "manager id", "id"],
}

OPTIONAL_METADATA_COLUMNS = [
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
    "source_file",
]


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    field: str
    message: str


@dataclass(frozen=True)
class NormalizedUniverse:
    funds: pd.DataFrame
    returns: pd.DataFrame
    issues: list[ValidationIssue]
    source_rows: pd.DataFrame


def load_csvs(files: Iterable[str | Path]) -> pd.DataFrame:
    frames = []
    for file in files:
        frame = pd.read_csv(file)
        frame["source_file"] = Path(file).name
        frames.append(frame)
    if not frames:
        raise ValueError("At least one CSV is required.")
    return pd.concat(frames, ignore_index=True)


def normalize_universe(raw: pd.DataFrame) -> NormalizedUniverse:
    if raw.empty:
        raise ValueError("Uploaded CSV is empty.")

    source_rows = raw.copy()
    frame = raw.copy()
    frame.columns = [_clean_column(c) for c in frame.columns]
    frame = _apply_aliases(frame)

    issues: list[ValidationIssue] = []
    if "fund_name" not in frame.columns:
        raise ValueError("CSV must include a fund/manager name column.")

    frame["fund_name"] = frame["fund_name"].astype(str).str.strip()
    frame["fund_id"] = frame.get("fund_id", frame["fund_name"]).astype(str).map(_stable_fund_id)

    duplicate_name_rows = frame.duplicated(subset=["fund_id"], keep=False)
    if duplicate_name_rows.any() and not _looks_like_long_returns(frame):
        issues.append(
            ValidationIssue(
                "warning",
                "fund_id",
                "Duplicate fund identifiers detected. Rows were consolidated by normalized fund name.",
            )
        )

    funds = _build_fund_metadata(frame)
    returns = _extract_returns(frame)
    issues.extend(_validate_metadata(funds))
    issues.extend(_validate_returns(returns, funds))
    returns = _consolidate_duplicate_returns(returns)

    return NormalizedUniverse(
        funds=funds.sort_values("fund_name").reset_index(drop=True),
        returns=returns.sort_values(["fund_id", "date"]).reset_index(drop=True),
        issues=issues,
        source_rows=source_rows,
    )


def _clean_column(column: str) -> str:
    return re.sub(r"\s+", " ", str(column).strip().lower().replace("_", " "))


def _apply_aliases(frame: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for canonical, aliases in CANONICAL_ALIASES.items():
        for col in frame.columns:
            if col == canonical or col in aliases:
                rename_map[col] = canonical
                break
    for col in frame.columns:
        if col in {"date", "month", "period"}:
            rename_map[col] = "date"
        if col in {"return", "monthly return", "monthly_return"}:
            rename_map[col] = "return"
    return frame.rename(columns=rename_map)


def _stable_fund_id(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return cleaned or "unknown-fund"


def _looks_like_long_returns(frame: pd.DataFrame) -> bool:
    return "date" in frame.columns and "return" in frame.columns


def _build_fund_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    metadata_cols = [c for c in ["fund_id", "fund_name", *OPTIONAL_METADATA_COLUMNS] if c in frame.columns]
    funds = frame[metadata_cols].copy()
    for col in OPTIONAL_METADATA_COLUMNS:
        if col not in funds.columns:
            funds[col] = ""
    funds["aum_millions"] = funds["aum_millions"].map(parse_money_millions)
    funds["notice_period_days"] = funds["notice_period_days"].map(parse_days)
    funds["minimum_investment"] = funds["minimum_investment"].map(parse_money_millions)
    funds["inception_date"] = pd.to_datetime(funds["inception_date"], errors="coerce").dt.date.astype(str).replace("NaT", "")
    funds = (
        funds.groupby("fund_id", as_index=False)
        .agg(
            fund_name=("fund_name", "first"),
            firm_name=("firm_name", _first_non_empty),
            vehicle_type=("vehicle_type", _first_non_empty),
            strategy=("strategy", _first_non_empty),
            sub_strategy=("sub_strategy", _first_non_empty),
            liquidity_terms=("liquidity_terms", _first_non_empty),
            lockup_terms=("lockup_terms", _first_non_empty),
            notice_period_days=("notice_period_days", "max"),
            gate_terms=("gate_terms", _first_non_empty),
            fee_terms=("fee_terms", _first_non_empty),
            aum_millions=("aum_millions", "max"),
            inception_date=("inception_date", _first_non_empty),
            minimum_investment=("minimum_investment", "max"),
            benchmark_hint=("benchmark_hint", _first_non_empty),
            operational_status=("operational_status", _first_non_empty),
            data_source=("data_source", _join_unique),
            qualitative_notes=("qualitative_notes", _join_unique),
            source_file=("source_file", _join_unique),
        )
    )
    return funds


def _extract_returns(frame: pd.DataFrame) -> pd.DataFrame:
    if _looks_like_long_returns(frame):
        returns = frame[["fund_id", "fund_name", "date", "return"]].copy()
        returns["date"] = pd.to_datetime(returns["date"], errors="coerce").dt.to_period("M").dt.to_timestamp("M")
        returns["return"] = returns["return"].map(parse_return)
        return returns.dropna(subset=["date", "return"])

    month_cols = [col for col in frame.columns if _parse_month_label(col) is not None]
    if not month_cols:
        return pd.DataFrame(columns=["fund_id", "fund_name", "date", "return"])

    melted = frame[["fund_id", "fund_name", *month_cols]].melt(
        id_vars=["fund_id", "fund_name"],
        var_name="date",
        value_name="return",
    )
    melted["date"] = melted["date"].map(_parse_month_label)
    melted["return"] = melted["return"].map(parse_return)
    return melted.dropna(subset=["date", "return"])


def _consolidate_duplicate_returns(returns: pd.DataFrame) -> pd.DataFrame:
    if returns.empty:
        return returns
    return (
        returns.groupby(["fund_id", "fund_name", "date"], as_index=False)
        .agg(return_value=("return", "mean"))
        .rename(columns={"return_value": "return"})
    )


def parse_return(value: object) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, str):
        stripped = value.strip()
        if stripped in {"", "-", "n/a", "na", "null"}:
            return np.nan
        is_percent = stripped.endswith("%")
        stripped = stripped.replace("%", "").replace(",", "")
        try:
            number = float(stripped)
        except ValueError:
            return np.nan
        return number / 100 if is_percent or abs(number) > 1 else number
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number / 100 if abs(number) > 1 else number


def parse_money_millions(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower().replace(",", "").replace("$", "")
    if text in {"", "-", "n/a", "na", "null", "nan"}:
        return np.nan
    multiplier = 1.0
    if text.endswith("bn") or text.endswith("b"):
        multiplier = 1000.0
        text = re.sub(r"bn?$", "", text).strip()
    elif text.endswith("mm") or text.endswith("m"):
        text = re.sub(r"m{1,2}$", "", text).strip()
    try:
        return float(text) * multiplier
    except ValueError:
        return np.nan


def parse_days(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if text in {"", "-", "n/a", "na", "null", "nan"}:
        return np.nan
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return np.nan
    days = float(match.group(1))
    if "month" in text:
        return days * 30
    if "quarter" in text:
        return days * 90
    return days


def _parse_month_label(label: str) -> pd.Timestamp | None:
    cleaned = str(label).strip()
    if not re.search(r"\d{4}", cleaned):
        return None
    parsed = pd.to_datetime(cleaned, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.to_period("M").to_timestamp("M")


def _validate_metadata(funds: pd.DataFrame) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for field in ["firm_name", "strategy", "liquidity_terms", "fee_terms", "aum_millions", "operational_status"]:
        if field in {"aum_millions", "notice_period_days", "minimum_investment"}:
            missing = funds[field].isna().sum()
        else:
            missing = funds[field].astype(str).str.strip().eq("").sum()
        if missing:
            issues.append(ValidationIssue("warning", field, f"{missing} fund(s) missing {field.replace('_', ' ')}."))

    watchlist = funds["operational_status"].astype(str).str.lower().str.contains("watch|restricted|redeem|hold", regex=True, na=False).sum()
    if watchlist:
        issues.append(ValidationIssue("warning", "operational_status", f"{watchlist} fund(s) have watchlist/restricted operational status."))
    return issues


def _validate_returns(returns: pd.DataFrame, funds: pd.DataFrame) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if returns.empty:
        return [ValidationIssue("error", "returns", "No monthly return columns or long-format return rows were detected.")]

    counts = returns.groupby("fund_id")["date"].nunique()
    short = counts[counts < 12]
    if not short.empty:
        issues.append(ValidationIssue("warning", "returns", f"{len(short)} fund(s) have fewer than 12 monthly returns."))

    ranges = returns.groupby("fund_id")["date"].agg(["min", "max"])
    if ranges["min"].nunique() > 1 or ranges["max"].nunique() > 1:
        issues.append(ValidationIssue("warning", "date_range", "Funds have inconsistent return date ranges. Metrics use overlapping benchmark dates where needed."))

    unknown = set(returns["fund_id"]) - set(funds["fund_id"])
    if unknown:
        issues.append(ValidationIssue("error", "fund_id", f"Returns reference unknown fund identifiers: {', '.join(sorted(unknown))}."))

    duplicate_periods = returns.duplicated(subset=["fund_id", "date"], keep=False)
    if duplicate_periods.any():
        affected = returns.loc[duplicate_periods, "fund_id"].nunique()
        issues.append(ValidationIssue("warning", "returns", f"{affected} fund(s) have duplicate monthly return observations."))

    outliers = returns[returns["return"].abs() > 0.20]
    if not outliers.empty:
        issues.append(ValidationIssue("warning", "returns", f"{outliers['fund_id'].nunique()} fund(s) include monthly returns above +/-20%; review for decimal/percent errors or true extreme events."))

    zeroish = returns.groupby("fund_id")["return"].apply(lambda s: (s.abs() < 0.0001).mean())
    stale = zeroish[zeroish >= 0.5]
    if not stale.empty:
        issues.append(ValidationIssue("warning", "returns", f"{len(stale)} fund(s) have mostly zero returns, which may indicate stale marks."))

    full_months = pd.period_range(returns["date"].min(), returns["date"].max(), freq="M")
    missing_counts = len(full_months) - counts
    missing = missing_counts[missing_counts > 0]
    if not missing.empty:
        issues.append(ValidationIssue("warning", "returns", f"{len(missing)} fund(s) have missing months within the universe date range."))
    return issues


def _first_non_empty(values: pd.Series) -> str:
    for value in values:
        if pd.notna(value) and str(value).strip():
            return str(value).strip()
    return ""


def _join_unique(values: pd.Series) -> str:
    unique = []
    for value in values:
        if pd.notna(value) and str(value).strip() and str(value).strip() not in unique:
            unique.append(str(value).strip())
    return " | ".join(unique)
