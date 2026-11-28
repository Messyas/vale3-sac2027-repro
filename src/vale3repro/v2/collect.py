"""Collect immutable v2 snapshots: Yahoo daily prices, BCB CDI/Selic, and multi-company CVM extracts."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import time
from urllib.parse import quote
import zipfile

import requests

from vale3repro.v2 import V2_CONFIG, V2_DATA, V2_SNAPSHOT

YAHOO_CHART = "https://query1.finance.yahoo.com/v8/finance/chart/"
CVM_ARCHIVE = "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/{kind}/DADOS/{name}"
BCB_SGS = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados?formato=json&dataInicial={start}&dataFinal={end}"

STATEMENTS = ("BPA", "DRE", "DFC_MI")
FIXED_TIME = (2026, 1, 1, 0, 0, 0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, path: Path, refresh: bool = False) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    if not refresh and path.is_file() and meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = V2_CONFIG["collection"]
    for attempt in range(cfg["retries"]):
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            with requests.get(
                url,
                stream=True,
                timeout=cfg["timeout_seconds"],
                headers={"User-Agent": "Mozilla/5.0 (academic reproducibility v2)"},
            ) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as out:
                    for chunk in resp.iter_content(1024 * 1024):
                        out.write(chunk)
            if path.suffix == ".zip":
                with zipfile.ZipFile(tmp) as zf:
                    bad = zf.testzip()
                    if bad:
                        raise ValueError(f"Corrupt zip member: {bad}")
            tmp.replace(path)
            rec = {
                "url": url,
                "file": path.relative_to(V2_SNAPSHOT).as_posix()
                if path.is_relative_to(V2_SNAPSHOT)
                else path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            meta_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            return rec
        except (requests.RequestException, OSError, ValueError, zipfile.BadZipFile) as exc:
            tmp.unlink(missing_ok=True)
            if attempt + 1 == cfg["retries"]:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            time.sleep(2**attempt)
    raise RuntimeError(f"Unreachable download failure: {url}")


def collect_yahoo(refresh: bool = False) -> list[dict]:
    cfg = V2_CONFIG["collection"]
    p1 = int(datetime.fromisoformat(cfg["yahoo_start"]).replace(tzinfo=timezone.utc).timestamp())
    p2 = int(datetime.fromisoformat(cfg["yahoo_end_exclusive"]).replace(tzinfo=timezone.utc).timestamp())
    symbols: dict[str, str] = {}
    for asset in V2_CONFIG["assets"]:
        symbols[asset["id"].lower()] = asset["symbol"]
    for key, sym in V2_CONFIG["aux_symbols"].items():
        symbols[key.lower()] = sym
    records = []
    for name, sym in sorted(symbols.items()):
        url = (
            f"{YAHOO_CHART}{quote(sym, safe='')}?period1={p1}&period2={p2}"
            "&interval=1d&events=div%2Csplits"
        )
        dest = V2_SNAPSHOT / "yahoo" / f"{name}.json"
        rec = download(url, dest, refresh=refresh)
        rec["symbol"] = sym
        records.append(rec)
        print(f"Yahoo OK: {name:8s} ({sym})", flush=True)
    return records


def collect_bcb(refresh: bool = False) -> list[dict]:
    cfg = V2_CONFIG["collection"]
    records = []
    for code, name in [(4391, "cdi_monthly"), (4390, "selic_monthly")]:
        url = BCB_SGS.format(code=code, start=cfg["bcb_start"], end=cfg["bcb_end"])
        dest = V2_SNAPSHOT / "bcb" / f"{name}.json"
        rec = download(url, dest, refresh=refresh)
        rec["sgs_code"] = code
        records.append(rec)
        print(f"BCB OK: {name} (SGS {code})", flush=True)
    return records


def _cvm_members(name: str) -> list[str]:
    stem = name.removesuffix(".zip")
    prefix, year = stem.rsplit("_", 1)
    return [f"{stem}.csv"] + [f"{prefix}_{s}_con_{year}.csv" for s in STATEMENTS]


def _filter_companies(content: bytes, company_codes: set[int]) -> bytes:
    lines = content.splitlines(keepends=True)
    header, rows = lines[0], lines[1:]
    col_idx = header.rstrip(b"\r\n").split(b";").index(b"CD_CVM")
    kept = []
    for line in rows:
        fields = line.rstrip(b"\r\n").split(b";")
        raw_val = fields[col_idx].strip() if len(fields) > col_idx else b""
        if raw_val.isdigit() and int(raw_val) in company_codes:
            kept.append(line)
    return header + b"".join(kept)


def collect_cvm(refresh: bool = False) -> list[dict]:
    cfg = V2_CONFIG["collection"]
    company_codes: set[int] = set()
    for asset in V2_CONFIG["assets"]:
        company_codes.update(int(c) for c in asset.get("cvm_codes", []))
    out_dir = V2_SNAPSHOT / "cvm_panel"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(prefix="cvm-v2-") as tmpdir:
        for year in range(cfg["first_cvm_year"], cfg["last_cvm_year"] + 1):
            kinds = ["ITR"] if year == cfg["last_cvm_year"] else ["DFP", "ITR"]
            for kind in kinds:
                name = f"{kind.lower()}_cia_aberta_{year}.zip"
                target = out_dir / name
                meta_path = target.with_suffix(".zip.meta.json")
                if not refresh and target.is_file() and meta_path.is_file():
                    records.append(json.loads(meta_path.read_text(encoding="utf-8")))
                    continue
                url = CVM_ARCHIVE.format(kind=kind, name=name)
                src_zip = Path(tmpdir) / name
                raw_rec = download(url, src_zip, refresh=True)
                with (
                    zipfile.ZipFile(src_zip) as full,
                    zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as small,
                ):
                    for member in _cvm_members(name):
                        if member not in full.namelist():
                            continue
                        info = zipfile.ZipInfo(member, date_time=FIXED_TIME)
                        info.create_system = 3
                        info.external_attr = 0o600 << 16
                        info.compress_type = zipfile.ZIP_DEFLATED
                        small.writestr(info, _filter_companies(full.read(member), company_codes))
                src_zip.unlink(missing_ok=True)
                rec = {
                    "url": url,
                    "source_sha256": raw_rec["sha256"],
                    "source_bytes": raw_rec["bytes"],
                    "retrieved_at_utc": raw_rec["retrieved_at_utc"],
                    "file": target.relative_to(V2_SNAPSHOT).as_posix(),
                    "bytes": target.stat().st_size,
                    "sha256": sha256_file(target),
                    "company_codes": sorted(company_codes),
                }
                meta_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
                records.append(rec)
                print(f"CVM OK: {kind} {year} -> {target.stat().st_size:,} B", flush=True)
    return records


def main(refresh: bool = False) -> dict:
    V2_DATA.mkdir(parents=True, exist_ok=True)
    manifest = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "yahoo": collect_yahoo(refresh=refresh),
        "bcb": collect_bcb(refresh=refresh),
        "cvm": collect_cvm(refresh=refresh),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (V2_DATA / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Collected v2 snapshot: {len(manifest['yahoo'])} Yahoo, "
        f"{len(manifest['bcb'])} BCB, {len(manifest['cvm'])} CVM extracts.",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    main()

