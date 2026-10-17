"""Recorded public downloads with bounded retries and atomic replacement."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import zipfile
import requests
from vale3repro import config

YAHOO_CHART = "https://query1.finance.yahoo.com/v8/finance/chart/"
FRED_IRON = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PIORECRUSDM"
CVM_ARCHIVE = "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/{kind}/DADOS/{name}"


def fetch(url: str, path: Path, offline: bool, refresh: bool = False) -> dict:
    path = Path(path)
    metadata = path.with_suffix(path.suffix + ".meta.json")
    if offline and not path.is_file():
        raise FileNotFoundError(f"Missing offline source: {path.name}")
    if not offline and (refresh or not path.exists()):
        settings = config.STUDY["collection"]
        for attempt in range(settings["retries"]):
            temporary = path.with_suffix(path.suffix + ".part")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with requests.get(
                    url,
                    stream=True,
                    timeout=settings["timeout_seconds"],
                    headers={}
                    if "fred.stlouisfed.org/" in url
                    else {"User-Agent": "Mozilla/5.0 (academic reproducibility)"},
                ) as response:
                    response.raise_for_status()
                    with temporary.open("wb") as stream:
                        for chunk in response.iter_content(1024 * 1024):
                            stream.write(chunk)
                if path.suffix == ".zip":
                    with zipfile.ZipFile(temporary) as archive:
                        bad = archive.testzip()
                        if bad:
                            raise ValueError(f"Corrupt ZIP member: {bad}")
                temporary.replace(path)
                record = describe(url, path)
                record["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
                metadata.write_text(
                    json.dumps(record, indent=2) + "\n", encoding="utf-8"
                )
                return record
            except (
                requests.RequestException,
                OSError,
                ValueError,
                zipfile.BadZipFile,
            ) as exc:
                temporary.unlink(missing_ok=True)
                if attempt + 1 == settings["retries"]:
                    raise RuntimeError(
                        f"Download failed after {attempt + 1} attempts: {url}: {exc}"
                    ) from exc
                time.sleep(2**attempt)
    record = describe(url, path)
    if metadata.is_file():
        record.update(json.loads(metadata.read_text(encoding="utf-8")))
    return record


def describe(url, path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "url": url,
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }
