"""Reduce CVM ITR/DFP archives to the rows used for VALE3 (CD_CVM 4170).

Lines are copied byte for byte, so the reduced archives parse exactly like the
original ones for this company. Only the members read by build_dataset.py are kept.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

COMPANY_CODE = 4170
STATEMENTS = ("BPA", "DRE", "DFC_MI")
FIXED_TIME = (2026, 1, 1, 0, 0, 0)


def members(name: str) -> list[str]:
    stem = name.removesuffix(".zip")
    prefix, year = stem.rsplit("_", 1)
    return [f"{stem}.csv"] + [f"{prefix}_{s}_con_{year}.csv" for s in STATEMENTS]


def keep_company_rows(content: bytes) -> bytes:
    lines = content.splitlines(keepends=True)
    header, rows = lines[0], lines[1:]
    column = header.rstrip(b"\r\n").split(b";").index(b"CD_CVM")
    kept = []
    for line in rows:
        fields = line.rstrip(b"\r\n").split(b";")
        value = fields[column].strip() if len(fields) > column else b""
        if value.isdigit() and int(value) == COMPANY_CODE:
            kept.append(line)
    return header + b"".join(kept)


def reduce_archive(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(source) as full,
        zipfile.ZipFile(
            target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as small,
    ):
        for member in members(source.name):
            info = zipfile.ZipInfo(member, date_time=FIXED_TIME)
            info.create_system = 3
            info.external_attr = 0o600 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            small.writestr(info, keep_company_rows(full.read(member)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("target_dir", type=Path)
    args = parser.parse_args()
    for source in sorted(args.source_dir.glob("*_cia_aberta_*.zip")):
        reduce_archive(source, args.target_dir / source.name)
        print(f"Reduced {source.name}", flush=True)


if __name__ == "__main__":
    main()
