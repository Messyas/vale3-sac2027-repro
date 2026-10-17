"""Collect the current iron-ore vintage for diagnostic use only."""

from datetime import date, timedelta
from vale3repro import config
from vale3repro.collect.sources import FRED_IRON, fetch


def collect(folder):
    settings = config.STUDY["collection"]
    end = date.fromisoformat(settings["end_exclusive"]) - timedelta(days=1)
    url = FRED_IRON + f"&cosd={settings['start']}&coed={end.isoformat()}"
    return [fetch(url, folder / "iron.csv", False, True)]
