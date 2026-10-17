"""Retain deterministic company extracts and temporary-archive provenance."""

from pathlib import Path
import tempfile
import json
from vale3repro import config
from vale3repro.collect.extract_cvm import reduce_archive
from vale3repro.collect.sources import CVM_ARCHIVE, describe, fetch


def collect(folder):
    settings = config.STUDY["collection"]
    records = []
    with tempfile.TemporaryDirectory(prefix="cvm-downloads-") as directory:
        for year in range(settings["first_cvm_year"], settings["last_cvm_year"] + 1):
            # No annual filing exists for the final year at the September cutoff.
            kinds = ["ITR"] if year == settings["last_cvm_year"] else ["DFP", "ITR"]
            for kind in kinds:
                name = f"{kind.lower()}_cia_aberta_{year}.zip"
                source = Path(directory) / name
                url = CVM_ARCHIVE.format(kind=kind, name=name)
                record = fetch(url, source, False, True)
                target = folder / "cvm_vale" / name
                reduce_archive(source, target)
                record["extract"] = describe(url, target)
                record["extract"]["file"] = "cvm_vale/" + name
                target.with_suffix(".zip.meta.json").write_text(
                    json.dumps(record, indent=2) + "\n", encoding="utf-8"
                )
                records.append(record)
                source.unlink()
                print(f"Collected and reduced CVM {kind} {year}", flush=True)
    return records
