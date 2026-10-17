"""Read dividend-adjusted prices with the frozen study horizon."""

import json
import pandas as pd
from vale3repro import config
from vale3repro.collect.sources import YAHOO_CHART, fetch


def prices(symbol, name, offline, refresh=False, *, raw):
    path = raw / (name + ".json")
    source = fetch(
        YAHOO_CHART + symbol + "?range=20y&interval=1d", path, offline, refresh
    )
    result = json.loads(path.read_text())["chart"]["result"][0]
    tz = result["meta"]["exchangeTimezoneName"]
    dates = (
        pd.to_datetime(result["timestamp"], unit="s", utc=True)
        .tz_convert(tz)
        .tz_localize(None)
        .normalize()
    )
    values = result["indicators"]["adjclose"][0]["adjclose"]
    series = pd.Series(values, index=dates, name=name).dropna().sort_index()
    series = series[
        series.index < pd.Timestamp.now(tz=tz).normalize().tz_localize(None)
    ]
    # The frozen study ends at the August 2026 decision and uses September
    # only to form its target; later prices must not affect reconstruction.
    after_target = (pd.Period(config.LAST_DECISION_MONTH, freq="M") + 2).start_time
    series = series[series.index < after_target]
    source["nonpositive_prices_excluded"] = [
        str(d.date()) for d in series.index[series.le(0)]
    ]
    series = series.where(series.gt(0)).dropna()
    if series.index.duplicated().any():
        raise ValueError("Invalid price history: " + name)
    return series, source
