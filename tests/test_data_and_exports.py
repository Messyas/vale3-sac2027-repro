"""Verify deterministic extraction, source failures, live diffs and paper artifacts."""

import hashlib
import json
from unittest.mock import MagicMock
import zipfile

import pandas as pd
from PIL import Image
import pytest
import requests

from vale3repro import config
from vale3repro.collect import sources
from vale3repro.collect.extract_cvm import FIXED_TIME, members, reduce_archive
from vale3repro.collect.live import difference_report
from vale3repro.figures import NAMES


def test_download_retry_provenance_and_error_url(tmp_path, monkeypatch):
    url = "https://example.org/public.csv"
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = [b"a,b\n1,2\n"]
    get = MagicMock(
        side_effect=[requests.Timeout("timeout"), requests.Timeout("timeout"), response]
    )
    monkeypatch.setattr(sources.requests, "get", get)
    waits = []
    monkeypatch.setattr(sources.time, "sleep", waits.append)
    path = tmp_path / "public.csv"
    record = sources.fetch(url, path, False)
    assert get.call_count == 3 and waits == [1, 2]
    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["bytes"] == 8 and record["url"] == url
    assert record["retrieved_at_utc"].endswith("+00:00")
    assert json.loads(path.with_suffix(".csv.meta.json").read_text()) == record
    get.side_effect = requests.Timeout("timeout")
    with pytest.raises(RuntimeError, match="https://example.org/public.csv"):
        sources.fetch(url, tmp_path / "failed.csv", False)


def test_offline_read_never_requests_network(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline build attempted a request")

    monkeypatch.setattr(sources.requests, "get", forbidden)
    path = tmp_path / "public.csv"
    path.write_bytes(b"x\n1\n")
    assert sources.fetch("https://example.org/public.csv", path, True)["bytes"] == 4
    with pytest.raises(FileNotFoundError):
        sources.fetch("https://example.org/public.csv", tmp_path / "missing.csv", True)


def test_company_extractor_is_deterministic_and_preserves_bytes(tmp_path):
    source = tmp_path / "dfp_cia_aberta_2011.zip"
    content = b"CD_CVM;VALUE\r\n4170;10\r\n9999;20\r\n004170;30\r\n"
    with zipfile.ZipFile(source, "w") as archive:
        for name in members(source.name):
            archive.writestr(name, content)
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    reduce_archive(source, first)
    reduce_archive(source, second)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as archive:
        assert archive.namelist() == members(source.name)
        for info in archive.infolist():
            assert info.date_time == FIXED_TIME
            assert info.create_system == 3 and info.external_attr == 0o600 << 16
            assert (
                archive.read(info.filename)
                == b"CD_CVM;VALUE\r\n4170;10\r\n004170;30\r\n"
            )


def test_live_diff_counts_missing_and_numeric_changes():
    before = pd.DataFrame(
        {"month": ["a", "b"], "x": [1.0, 2.0], "date": ["old", "same"]}
    )
    after = pd.DataFrame(
        {"month": ["a", "b"], "x": [1.0, 4.0], "date": ["new", "same"]}
    )
    changed, columns = difference_report(before, after)
    assert changed == 2
    assert set(columns.column) == {"x", "date"}
    assert (
        columns.loc[columns.column == "x", "maximum_absolute_difference"].iloc[0] == 2
    )
    assert pd.isna(
        columns.loc[columns.column == "date", "maximum_absolute_difference"].iloc[0]
    )


def test_five_tables_and_booktabs_exports():
    for number, count in enumerate([5, 6, 10, 10, 6], 1):
        path = config.OUTPUT / "tables" / f"table{number}.csv"
        assert len(pd.read_csv(path)) == count
        latex = path.with_suffix(".tex").read_text(encoding="utf-8")
        assert all(
            command in latex for command in [r"\toprule", r"\midrule", r"\bottomrule"]
        )
    table = pd.read_csv(config.OUTPUT / "tables/table3.csv")
    assert table.loc[table.period == "2026_check", "cw_p"].isna().all()


def test_seven_figures_have_300dpi_and_anonymous_metadata():
    assert {p.name for p in config.FIGURES.glob("*.png")} == set(NAMES)
    for name in NAMES:
        with Image.open(config.FIGURES / name) as image:
            assert all(299.9 <= value <= 300.1 for value in image.info["dpi"])
            assert not any(
                key.lower() in {"author", "creator", "comment"} for key in image.info
            )
            assert image.convert("RGB").getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.network
def test_live_yahoo_source_without_credentials(tmp_path):
    url = sources.YAHOO_CHART + "BHP?range=1mo&interval=1d"
    record = sources.fetch(url, tmp_path / "bhp.json", False)
    assert record["bytes"] > 0
