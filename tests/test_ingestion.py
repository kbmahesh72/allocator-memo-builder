import pandas as pd

from allocator_memo.ingestion import normalize_universe, parse_days, parse_money_millions, parse_return


def test_parse_return_handles_percent_and_decimal_values():
    assert parse_return("2.5%") == 0.025
    assert parse_return("0.025") == 0.025
    assert parse_return(2.5) == 0.025


def test_parse_institutional_money_and_notice_fields():
    assert parse_money_millions("$1.25bn") == 1250
    assert parse_money_millions("$750mm") == 750
    assert parse_days("45 days") == 45
    assert parse_days("2 months") == 60


def test_normalize_wide_messy_universe_extracts_metadata_and_returns():
    raw = pd.DataFrame(
        {
            "Manager Name": ["Alpha Fund", "Beta Fund"],
            "Asset Class": ["Macro", "Credit"],
            "Liquidity": ["Monthly", ""],
            "Fees": ["1/10", "1.5/15"],
            "Notes": ["good", "watch liquidity"],
            "2025-01": ["1.0%", "0.5%"],
            "2025-02": ["-0.5%", "0.4%"],
        }
    )

    universe = normalize_universe(raw)

    assert set(universe.funds["fund_name"]) == {"Alpha Fund", "Beta Fund"}
    assert len(universe.returns) == 4
    assert universe.returns["return"].sum().round(4) == 0.014
    assert any(issue.field == "liquidity_terms" for issue in universe.issues)


def test_duplicate_return_rows_are_flagged_and_consolidated():
    raw = pd.DataFrame(
        {
            "Manager Name": ["Alpha Fund", "Alpha Fund"],
            "Strategy": ["Market Neutral", "Market Neutral"],
            "Liquidity": ["Monthly", "Monthly"],
            "Fees": ["1/10", "1/10"],
            "AUM": ["$100mm", "$100mm"],
            "Ops Status": ["Approved", "Approved"],
            "2025-01": ["1.0%", "1.2%"],
        }
    )

    universe = normalize_universe(raw)

    assert len(universe.returns) == 1
    assert universe.returns.iloc[0]["return"] == 0.011
    assert any("duplicate monthly return" in issue.message for issue in universe.issues)
