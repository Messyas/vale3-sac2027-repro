"""Collect daily adjusted closes for the fixed study horizon."""

from datetime import datetime, timezone
from urllib.parse import quote
from vale3repro import config
from vale3repro.collect.sources import YAHOO_CHART, fetch

SYMBOLS = {
    "vale": "VALE3.SA",
    "ibovespa": "^BVSP",
    "usdbrl": "BRL=X",
    "bhp": "BHP",
    "rio": "RIO",
}


def collect(folder):
    settings = config.STUDY["collection"]
    start = int(
        datetime.fromisoformat(settings["start"])
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )
    end = int(
        datetime.fromisoformat(settings["end_exclusive"])
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )
    records = []
    for name, symbol in SYMBOLS.items():
        url = (
            f"{YAHOO_CHART}{quote(symbol, safe='')}?period1={start}&period2={end}"
            "&interval=1d&events=div%2Csplits"
        )
        records.append(fetch(url, folder / (name + ".json"), False, True))
        print(f"Collected Yahoo {symbol}", flush=True)
    return records
