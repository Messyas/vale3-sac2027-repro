"""Reconstruct accounting ratios from filings known at each decision date."""

import numpy as np
import pandas as pd


def fundamentals(records, cutoff):
    known = records[records.available_at.le(cutoff)].sort_values(
        ["available_at", "version", "document_id"]
    )
    known = (
        known.drop_duplicates("reference_period", keep="last")
        .set_index("reference_period")
        .sort_index()
    )
    empty = {
        k: np.nan
        for k in [
            "operating_margin_ttm",
            "cash_flow_to_assets_ttm",
            "revenue_growth_yoy",
        ]
    }
    empty.update(fundamentals_reference_period=pd.NaT, fundamentals_age_days=np.nan)
    if known.empty:
        return empty, []
    for period in reversed(known.index):
        used = set()

        def ttm(date, field):
            if date not in known.index:
                return np.nan
            used.add(date)
            row = known.loc[date]
            if date.month == 12:
                return row[field]
            annual = pd.Timestamp(date.year - 1, 12, 31)
            if annual not in known.index:
                return np.nan
            used.add(annual)
            return row[field] + known.loc[annual, field] - row[field + "_previous"]

        revenue = ttm(period, "revenue")
        prior = ttm(period - pd.DateOffset(years=1), "revenue")
        income, cash = ttm(period, "operating_income"), ttm(period, "cash_flow")
        assets = known.loc[period, "assets"]
        if not (
            np.isfinite([revenue, prior, income, cash, assets]).all()
            and revenue > 0
            and prior > 0
            and assets > 0
        ):
            continue
        result = {
            "operating_margin_ttm": income / revenue,
            "cash_flow_to_assets_ttm": cash / assets,
            "revenue_growth_yoy": revenue / prior - 1,
            "fundamentals_reference_period": period,
            "fundamentals_age_days": (cutoff - period).days,
        }
        audit = [
            dict(known.loc[d], reference_period=d, decision_date=cutoff)
            for d in sorted(used)
        ]
        return result, audit
    return empty, []
