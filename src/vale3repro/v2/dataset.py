"""Build strictly point-in-time multi-asset and multi-horizon datasets for v2."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from vale3repro.dataset.accounting import fundamentals
from vale3repro.v2 import V2_CONFIG, V2_PROCESSED, V2_SNAPSHOT


def load_yahoo_series(name: str) -> pd.Series:
    path = V2_SNAPSHOT / "yahoo" / f"{name.lower()}.json"
    result = json.loads(path.read_text(encoding="utf-8"))["chart"]["result"][0]
    tz = result["meta"]["exchangeTimezoneName"]
    dates = (
        pd.to_datetime(result["timestamp"], unit="s", utc=True)
        .tz_convert(tz)
        .tz_localize(None)
        .normalize()
    )
    values = result["indicators"]["adjclose"][0]["adjclose"]
    series = pd.Series(values, index=dates, name=name).dropna().sort_index()
    after_target = (pd.Period(V2_CONFIG["collection"]["last_decision_month"], freq="M") + 2).start_time
    series = series[series.index < after_target]
    series = series.where(series.gt(0)).dropna()
    series = series[~series.index.duplicated(keep="last")]
    return series


def load_bcb_monthly(name: str = "cdi_monthly") -> pd.Series:
    path = V2_SNAPSHOT / "bcb" / f"{name}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    dates = pd.to_datetime([r["data"] for r in raw], format="%d/%m/%Y") + pd.offsets.MonthEnd(0)
    vals = [float(r["valor"]) / 100.0 for r in raw]
    s = pd.Series(vals, index=dates, name=name).sort_index()
    return s[~s.index.duplicated(keep="last")]


def load_cvm_filings_panel() -> dict[int, pd.DataFrame]:
    """Parse all 31 reduced CVM archives once and index filings by CD_CVM."""
    cfg = V2_CONFIG["collection"]
    cvm_dir = V2_SNAPSHOT / "cvm_panel"
    rows_by_code: dict[int, list[dict]] = {}
    for year in range(cfg["first_cvm_year"], cfg["last_cvm_year"] + 1):
        kinds = ["ITR"] if year == cfg["last_cvm_year"] else ["DFP", "ITR"]
        for kind in kinds:
            prefix = f"{kind.lower()}_cia_aberta"
            name = f"{prefix}_{year}.zip"
            path = cvm_dir / name
            with zipfile.ZipFile(path) as zf:
                meta = pd.read_csv(zf.open(f"{prefix}_{year}.csv"), sep=";", encoding="latin1", dtype=str)
                meta["CD_CVM_INT"] = pd.to_numeric(meta["CD_CVM"], errors="coerce")
                meta = meta.dropna(subset=["CD_CVM_INT"]).copy()
                meta["CD_CVM_INT"] = meta["CD_CVM_INT"].astype(int)

                accounts = []
                for stmt, codes in [("BPA", ["1"]), ("DRE", ["3.01", "3.05"]), ("DFC_MI", ["6.01"])]:
                    member = f"{prefix}_{stmt}_con_{year}.csv"
                    if member not in zf.namelist():
                        continue
                    part = pd.read_csv(zf.open(member), sep=";", encoding="latin1", dtype=str)
                    part = part[part["CD_CONTA"].isin(codes)].copy()
                    if len(part):
                        part = part[part["MOEDA"].eq("REAL")].copy()
                        scale = part["ESCALA_MOEDA"].map({"MIL": 1000.0, "UNIDADE": 1.0})
                        part["amount"] = pd.to_numeric(part["VL_CONTA"], errors="coerce") * scale
                        part["CD_CVM_INT"] = pd.to_numeric(part["CD_CVM"], errors="coerce").astype("Int64")
                        accounts.append(part)
                if not accounts:
                    continue
                table = pd.concat(accounts, ignore_index=True)

                for cvm_code, meta_g in meta.groupby("CD_CVM_INT"):
                    tbl_g = table[table["CD_CVM_INT"].eq(cvm_code)]
                    if tbl_g.empty:
                        continue
                    bucket_list = rows_by_code.setdefault(int(cvm_code), [])
                    for m in meta_g.itertuples():
                        subset = tbl_g[tbl_g["DT_REFER"].eq(m.DT_REFER) & tbl_g["VERSAO"].eq(m.VERSAO)]
                        if subset.empty:
                            continue
                        rec = {
                            "reference_period": m.DT_REFER,
                            "available_at": str(pd.Timestamp(m.DT_RECEB).normalize() + pd.Timedelta(days=1)),
                            "version": m.VERSAO,
                            "document_id": m.ID_DOC,
                            "archive": name,
                        }
                        period = pd.Timestamp(m.DT_REFER)
                        for code, field in [
                            ("1", "assets"),
                            ("3.01", "revenue"),
                            ("3.05", "operating_income"),
                            ("6.01", "cash_flow"),
                        ]:
                            for offset, label in [(0, ""), (1, "_previous")]:
                                target = period - pd.DateOffset(years=offset)
                                sel = subset[
                                    subset["CD_CONTA"].eq(code)
                                    & subset["DT_FIM_EXERC"].eq(target.strftime("%Y-%m-%d"))
                                ]
                                if code != "1":
                                    sel = sel[sel["DT_INI_EXERC"].eq(f"{target.year}-01-01")]
                                vals = sel["amount"].dropna().unique()
                                rec[field + label] = float(vals[0]) if len(vals) == 1 else np.nan
                        bucket_list.append(rec)
    out: dict[int, pd.DataFrame] = {}
    for code, rows in rows_by_code.items():
        df = pd.DataFrame(rows)
        df["reference_period"] = pd.to_datetime(df["reference_period"])
        df["available_at"] = pd.to_datetime(df["available_at"])
        df["version"] = pd.to_numeric(df["version"])
        df["document_id"] = pd.to_numeric(df["document_id"])
        out[code] = df
    return out


def build_monthly_asset(
    asset: dict,
    series_map: dict[str, pd.Series],
    cdi_monthly: pd.Series,
    cvm_panel: dict[int, pd.DataFrame],
    first_month: str,
    include_fundamentals: bool,
) -> pd.DataFrame:
    aid = asset["id"]
    s = series_map[aid.lower()]
    monthly = s.resample("ME").last()
    dates = pd.Series(s.index, index=s.index).resample("ME").last()

    frame = pd.DataFrame(index=monthly.index)
    frame.index.name = "month"
    frame["asset"] = aid
    frame["sector"] = asset["sector"]
    frame["cluster"] = asset["cluster"]
    frame["decision_date"] = dates
    frame["close"] = monthly
    frame["asset_return_1m"] = monthly.pct_change(fill_method=None)
    frame["asset_return_3m"] = monthly.pct_change(3, fill_method=None)
    frame["asset_return_12m"] = monthly.pct_change(12, fill_method=None)
    frame["sma_10m"] = monthly.rolling(10).mean()
    frame["above_sma_10m"] = (monthly > frame["sma_10m"]).astype(float)
    frame.loc[frame["sma_10m"].isna(), "above_sma_10m"] = np.nan
    frame["asset_volatility_21d"] = (
        s.pct_change(fill_method=None).rolling(21).std().resample("ME").last()
    )
    frame["next_month_return"] = monthly.shift(-1) / monthly - 1.0
    frame["label_available_at"] = dates.shift(-1)

    # Align risk-free rate for the target month (earned during month t -> t+1)
    next_month_idx = frame.index + pd.offsets.MonthEnd(1)
    frame["next_month_cdi"] = cdi_monthly.reindex(next_month_idx).to_numpy()

    # Align peer series strictly before B3 decision date (or 1-day prior for US index to avoid any look-ahead)
    peer_cols = []
    for pkey in asset["peers"]:
        ps = series_map[pkey]
        cutoff = dates - pd.Timedelta(days=1 if asset["market"] == "B3" else 0)
        aligned = ps.reindex(pd.DatetimeIndex(cutoff), method="ffill").to_numpy()
        col = f"peer_{pkey}_return_1m"
        frame[col] = pd.Series(aligned, index=frame.index).pct_change(fill_method=None)
        # For DJI where peer is ^GSPC (same US close), lag peer by 0 is valid since known at decision close t
        peer_cols.append(col)
    frame["peer_return_1m"] = frame[peer_cols].mean(axis=1, skipna=False)

    # FX return (strictly prior US/FX close)
    fx = series_map["usdbrl"]
    fx_aligned = fx.reindex(pd.DatetimeIndex(dates - pd.Timedelta(days=1)), method="ffill").to_numpy()
    frame["usdbrl_return_1m"] = pd.Series(fx_aligned, index=frame.index).pct_change(fill_method=None)

    last_decision = (
        pd.Period(V2_CONFIG["collection"]["last_decision_month"], freq="M")
        .to_timestamp(how="end")
        .normalize()
    )
    frame = frame.loc[f"{first_month}-01" : last_decision].copy()

    if include_fundamentals and asset.get("cvm_codes"):
        parts = [cvm_panel[c] for c in asset["cvm_codes"] if c in cvm_panel]
        if parts:
            records = pd.concat(parts, ignore_index=True)
            for month_idx, row in frame.iterrows():
                if pd.isna(row.decision_date):
                    continue
                vals, _ = fundamentals(records, row.decision_date)
                for k, v in vals.items():
                    frame.loc[month_idx, k] = v

    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame.reset_index()


def build_weekly_asset(
    asset: dict,
    series_map: dict[str, pd.Series],
    cdi_monthly: pd.Series,
) -> pd.DataFrame:
    aid = asset["id"]
    s = series_map[aid.lower()]
    weekly = s.resample("W-FRI").last().dropna()
    dates = pd.Series(s.index, index=s.index).resample("W-FRI").last().dropna()
    common_idx = weekly.index.intersection(dates.index)
    weekly = weekly.loc[common_idx]
    dates = dates.loc[common_idx]

    frame = pd.DataFrame(index=weekly.index)
    frame.index.name = "week"
    frame["asset"] = aid
    frame["sector"] = asset["sector"]
    frame["cluster"] = asset["cluster"]
    frame["decision_date"] = dates
    frame["close"] = weekly
    frame["asset_return_1w"] = weekly.pct_change(fill_method=None)
    frame["asset_return_4w"] = weekly.pct_change(4, fill_method=None)
    frame["asset_return_12w"] = weekly.pct_change(12, fill_method=None)
    frame["asset_volatility_21d"] = (
        s.pct_change(fill_method=None).rolling(21).std().reindex(dates, method="ffill").to_numpy()
    )
    frame["next_week_return"] = weekly.shift(-1) / weekly - 1.0
    frame["label_available_at"] = dates.shift(-1)

    # Approximate weekly CDI from monthly CDI of the target week's month
    next_week_me = pd.DatetimeIndex(frame["label_available_at"].fillna(frame["decision_date"])) + pd.offsets.MonthEnd(0)
    m_cdi = cdi_monthly.reindex(next_week_me).to_numpy()
    frame["next_week_cdi"] = np.power(1.0 + np.nan_to_num(m_cdi, nan=0.0), 1.0 / 4.3333) - 1.0

    peer_cols = []
    for pkey in asset["peers"]:
        ps = series_map[pkey]
        cutoff = dates - pd.Timedelta(days=1 if asset["market"] == "B3" else 0)
        aligned = ps.reindex(pd.DatetimeIndex(cutoff), method="ffill").to_numpy()
        col = f"peer_{pkey}_return_1w"
        frame[col] = pd.Series(aligned, index=frame.index).pct_change(fill_method=None)
        peer_cols.append(col)
    frame["peer_return_1w"] = frame[peer_cols].mean(axis=1, skipna=False)

    hcfg = V2_CONFIG["horizons"]["weekly"]
    frame = frame.loc[hcfg["first_date"] : hcfg["last_decision_date"]].copy()
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame.reset_index()


def main() -> dict:
    V2_PROCESSED.mkdir(parents=True, exist_ok=True)
    series_map: dict[str, pd.Series] = {}
    for asset in V2_CONFIG["assets"]:
        series_map[asset["id"].lower()] = load_yahoo_series(asset["id"].lower())
    for key in V2_CONFIG["aux_symbols"]:
        series_map[key.lower()] = load_yahoo_series(key.lower())

    cdi_monthly = load_bcb_monthly("cdi_monthly")
    cvm_panel = load_cvm_filings_panel()

    monthly_cvm_frames = []
    monthly_long_frames = []
    weekly_frames = []
    audit_rows = []

    for asset in V2_CONFIG["assets"]:
        aid = asset["id"]
        df_m = build_monthly_asset(
            asset, series_map, cdi_monthly, cvm_panel,
            first_month=V2_CONFIG["horizons"]["monthly_cvm"]["first_month"],
            include_fundamentals=True,
        )
        monthly_cvm_frames.append(df_m)

        n_pf = (
            int(df_m.dropna(subset=["peer_return_1m", "operating_margin_ttm", "cash_flow_to_assets_ttm", "revenue_growth_yoy", "next_month_return"]).shape[0])
            if "operating_margin_ttm" in df_m.columns
            else 0
        )
        n_p = int(df_m.dropna(subset=["peer_return_1m", "next_month_return"]).shape[0])

        n_long = 0
        if asset.get("long_history_eligible", False):
            df_l = build_monthly_asset(
                asset, series_map, cdi_monthly, cvm_panel,
                first_month=V2_CONFIG["horizons"]["monthly_long"]["first_month"],
                include_fundamentals=False,
            )
            monthly_long_frames.append(df_l)
            n_long = int(df_l.dropna(subset=["peer_return_1m", "next_month_return"]).shape[0])

        df_w = build_weekly_asset(asset, series_map, cdi_monthly)
        weekly_frames.append(df_w)
        n_w = int(df_w.dropna(subset=["peer_return_1w", "next_week_return"]).shape[0])

        audit_rows.append(
            {
                "asset": aid,
                "sector": asset["sector"],
                "cluster": asset["cluster"],
                "monthly_p_rows": n_p,
                "monthly_pf_rows": n_pf,
                "monthly_long_p_rows": n_long,
                "weekly_p_rows": n_w,
                "median_fund_age_days": float(df_m["fundamentals_age_days"].median())
                if "fundamentals_age_days" in df_m.columns and df_m["fundamentals_age_days"].notna().any()
                else np.nan,
            }
        )

    panel_m = pd.concat(monthly_cvm_frames, ignore_index=True)
    panel_l = pd.concat(monthly_long_frames, ignore_index=True)
    panel_w = pd.concat(weekly_frames, ignore_index=True)
    audit_df = pd.DataFrame(audit_rows)

    panel_m.to_csv(V2_PROCESSED / "panel_monthly_cvm.csv", index=False)
    panel_l.to_csv(V2_PROCESSED / "panel_monthly_long.csv", index=False)
    panel_w.to_csv(V2_PROCESSED / "panel_weekly.csv", index=False)
    audit_df.to_csv(V2_PROCESSED / "panel_audit.csv", index=False)

    manifest = {
        "assets": len(V2_CONFIG["assets"]),
        "files": {
            fname: hashlib.sha256((V2_PROCESSED / fname).read_bytes()).hexdigest()
            for fname in ["panel_monthly_cvm.csv", "panel_monthly_long.csv", "panel_weekly.csv", "panel_audit.csv"]
        },
    }
    (V2_PROCESSED / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(audit_df.to_string(index=False), flush=True)
    return manifest


if __name__ == "__main__":
    main()

