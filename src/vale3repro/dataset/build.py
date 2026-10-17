"""Download and prepare the fixed monthly VALE3 dataset."""

from __future__ import annotations
import argparse
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd
from vale3repro import config
from vale3repro.dataset.accounting import fundamentals
from vale3repro.dataset.prices import prices
from vale3repro.collect.sources import CVM_ARCHIVE, FRED_IRON, fetch

ROOT = config.ROOT
RAW = ROOT / "data/snapshot"
OUT = ROOT / "data/processed"
REFRESH = False
# The archived CSVs use CRLF; fixing it keeps hashes equal on every OS.
CSV_EOL = "\r\n"
FEATURES = {
    "A": ["iron_return_1m"],
    "B": ["iron_return_1m", "iron_return_3m", "ibovespa_return_1m", "usdbrl_return_1m"],
}
FEATURES["C"] = FEATURES["B"] + [
    "vale_return_1m",
    "vale_return_3m",
    "vale_volatility_21d",
]
FEATURES["D"] = FEATURES["C"] + [
    "operating_margin_ttm",
    "cash_flow_to_assets_ttm",
    "revenue_growth_yoy",
]


def get(url, name, offline, refresh=False):
    path = RAW / name
    return path, fetch(url, path, offline, refresh or REFRESH)


def filings(start, end, offline):
    rows, sources = [], []
    for year in range(start, end + 1):
        for kind in ["ITR"] if year == config.END_YEAR else ["DFP", "ITR"]:
            prefix = f"{kind.lower()}_cia_aberta"
            name = f"{prefix}_{year}.zip"
            url = CVM_ARCHIVE.format(kind=kind, name=name)
            if offline:
                # Offline runs read the VALE3 rows extracted by extract_cvm.py.
                path = RAW / "cvm_vale" / name
                source = fetch(url, path, offline=True)
            else:
                path, source = get(url, name, offline)
            sources.append(source)
            with zipfile.ZipFile(path) as z:
                meta = pd.read_csv(
                    z.open(f"{prefix}_{year}.csv"),
                    sep=";",
                    encoding="latin1",
                    dtype=str,
                )
                meta = meta[pd.to_numeric(meta.CD_CVM).eq(4170)].copy()
                accounts = []
                for statement, codes in [
                    ("BPA", ["1"]),
                    ("DRE", ["3.01", "3.05"]),
                    ("DFC_MI", ["6.01"]),
                ]:
                    member = f"{prefix}_{statement}_con_{year}.csv"
                    for part in pd.read_csv(
                        z.open(member),
                        sep=";",
                        encoding="latin1",
                        dtype=str,
                        chunksize=100000,
                    ):
                        part = part[
                            pd.to_numeric(part.CD_CVM).eq(4170)
                            & part.CD_CONTA.isin(codes)
                        ].copy()
                        if len(part):
                            if not part.MOEDA.eq("REAL").all():
                                raise ValueError("Unexpected currency")
                            scale = part.ESCALA_MOEDA.map({"MIL": 1000, "UNIDADE": 1})
                            if scale.isna().any():
                                raise ValueError("Unexpected scale")
                            part["amount"] = pd.to_numeric(part.VL_CONTA) * scale
                            accounts.append(part)
                if not accounts:
                    continue
                table = pd.concat(accounts)
                for m in meta.itertuples():
                    subset = table[
                        table.DT_REFER.eq(m.DT_REFER) & table.VERSAO.eq(m.VERSAO)
                    ]
                    record = {
                        "reference_period": m.DT_REFER,
                        "available_at": str(
                            pd.Timestamp(m.DT_RECEB).normalize() + pd.Timedelta(days=1)
                        ),
                        "version": m.VERSAO,
                        "document_id": m.ID_DOC,
                        "source_url": m.LINK_DOC,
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
                            selected = subset[
                                subset.CD_CONTA.eq(code)
                                & subset.DT_FIM_EXERC.eq(target.strftime("%Y-%m-%d"))
                            ]
                            if code != "1":
                                selected = selected[
                                    selected.DT_INI_EXERC.eq(f"{target.year}-01-01")
                                ]
                            vals = selected.amount.dropna().unique()
                            record[field + label] = (
                                float(vals[0]) if len(vals) == 1 else np.nan
                            )
                    rows.append(record)
            print(f"Prepared {kind} {year}", flush=True)
    frame = pd.DataFrame(rows)
    frame["reference_period"] = pd.to_datetime(frame.reference_period)
    frame["available_at"] = pd.to_datetime(frame.available_at)
    frame["version"] = pd.to_numeric(frame.version)
    frame["document_id"] = pd.to_numeric(frame.document_id)
    return frame, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--refresh", action="store_true", help="Download all public sources again"
    )
    parser.add_argument("--raw-dir", type=str)
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--end-year", type=int, default=config.END_YEAR)
    args = parser.parse_args()
    global RAW, OUT, REFRESH
    if args.raw_dir:
        RAW = ROOT / args.raw_dir
    if args.output_dir:
        OUT = ROOT / args.output_dir
    REFRESH = args.refresh and not args.offline
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sources = []
    series = {}
    for symbol, name in [
        ("VALE3.SA", "vale"),
        ("%5EBVSP", "ibovespa"),
        ("BRL=X", "usdbrl"),
        ("BHP", "bhp"),
        ("RIO", "rio"),
    ]:
        series[name], source = prices(
            symbol, name, args.offline, args.refresh and not args.offline, raw=RAW
        )
        sources.append(source)
    iron_path, source = get(
        FRED_IRON, "iron.csv", args.offline, args.refresh and not args.offline
    )
    sources.append(source)
    iron = pd.read_csv(iron_path, index_col=0, parse_dates=True).iloc[:, 0]
    iron = pd.to_numeric(iron, errors="coerce").dropna()
    # Conservative approximation, NOT reconstructed publication vintages.
    iron.index = iron.index + pd.offsets.MonthEnd(0) + pd.Timedelta(days=60)
    records, accounting_sources = filings(2011, args.end_year, args.offline)
    sources.extend(accounting_sources)
    records.to_csv(OUT / "filings.csv", index=False, lineterminator=CSV_EOL)
    monthly = series["vale"].resample("ME").last()
    frame = pd.DataFrame(index=monthly.index)
    frame.index.name = "month"
    # Decision is the last actual Brazilian session, not a possibly later calendar day.
    dates = (
        pd.Series(series["vale"].index, index=series["vale"].index)
        .resample("ME")
        .last()
    )
    frame["decision_date"] = dates
    frame["vale_return_1m"] = monthly.pct_change(fill_method=None)
    frame["vale_return_3m"] = monthly.pct_change(3, fill_method=None)
    frame["vale_volatility_21d"] = (
        series["vale"]
        .pct_change(fill_method=None)
        .rolling(21)
        .std()
        .resample("ME")
        .last()
    )
    frame["next_month_return"] = monthly.shift(-1) / monthly - 1
    frame["label_available_at"] = dates.shift(-1)
    for name in ["ibovespa", "usdbrl", "bhp", "rio"]:
        # FX previous day avoids incorporating a close later than B3.
        cutoff = dates - pd.Timedelta(days=1 if name in ["usdbrl", "bhp", "rio"] else 0)
        aligned = (
            series[name].reindex(pd.DatetimeIndex(cutoff), method="ffill").to_numpy()
        )
        frame[name + "_return_1m"] = pd.Series(aligned, index=frame.index).pct_change(
            fill_method=None
        )
    frame["peer_miner_return_1m"] = frame[["bhp_return_1m", "rio_return_1m"]].mean(
        axis=1, skipna=False
    )
    iron_features = pd.DataFrame(
        {
            "iron_return_1m": iron.pct_change(fill_method=None),
            "iron_return_3m": iron.pct_change(3, fill_method=None),
            "iron_assumed_available_at": iron.index,
        }
    )
    aligned = iron_features.reindex(pd.DatetimeIndex(dates), method="ffill")
    for name in iron_features:
        frame[name] = aligned[name].to_numpy()
    last_decision = (
        pd.Period(config.LAST_DECISION_MONTH, freq="M")
        .to_timestamp(how="end")
        .normalize()
    )
    frame = frame.loc[
        "2012-01-01" : min(last_decision, pd.Timestamp(args.end_year, 12, 31))
    ].copy()
    audit = []
    for month, row in frame.iterrows():
        values, provenance = fundamentals(records, row.decision_date)
        for key, value in values.items():
            frame.loc[month, key] = value
        audit.extend(provenance)
    frame.replace([np.inf, -np.inf], np.nan).to_csv(
        OUT / "dataset.csv", lineterminator=CSV_EOL
    )
    pd.DataFrame(audit).to_csv(
        OUT / "accounting_availability.csv", index=False, lineterminator=CSV_EOL
    )
    manifest = {
        "end_year": args.end_year,
        "sources": sources,
        "features": FEATURES,
        "rows": len(frame),
        "limitations": [
            "Exploratory retrospective analysis; no untouched test claim.",
            "BHP/RIO prior US close is a liquid equity proxy, not real-time iron ore spot.",
            "Iron current vintage with assumed 60-day publication delay; not point-in-time certified.",
            "CVM available archive versions only; historical completeness not certified.",
            "Yahoo adjusted historical prices; corporate actions not independently reconciled.",
            "Block E deferred: historical operational releases not yet assembled and reconciled.",
        ],
        "dataset_sha256": hashlib.sha256(
            (OUT / "dataset.csv").read_bytes()
        ).hexdigest(),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(frame.notna().sum().to_string(), flush=True)


if __name__ == "__main__":
    main()
