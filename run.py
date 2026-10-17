"""Entry point for the verified stages of the reproduction attempt."""

import argparse
import hashlib
import sys
import time
import json
import platform
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from vale3repro import config  # noqa: E402
from vale3repro.evaluation import primary  # noqa: E402
from vale3repro.validation import (
    require_primary_match,
    require_all_match,
    snapshot_integrity,
)  # noqa: E402


def build():
    from vale3repro.dataset import build as dataset

    checks = snapshot_integrity()
    if not all(row["passed"] for row in checks):
        raise ValueError("Snapshot integrity failed")
    print(f"Snapshot: {len(checks)} files verified", flush=True)
    previous = sys.argv
    try:
        sys.argv = ["build", "--offline"]
        dataset.main()
    finally:
        sys.argv = previous
    digest = hashlib.sha256(config.DATASET.read_bytes()).hexdigest()
    print(f"Dataset SHA-256: {digest}", flush=True)
    if digest != config.STUDY["study"]["dataset_sha256"]:
        raise ValueError("Dataset hash differs from the frozen reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "build",
            "primary",
            "supplementary",
            "exploratory",
            "distribution",
            "check",
            "all",
            "tables",
            "figures",
            "collect",
            "rebuild-live",
        ],
    )
    command = parser.parse_args().command
    started = time.perf_counter()
    if command in ["build", "all"]:
        build()
    if command in ["primary", "all"]:
        print(primary.main().to_string(index=False), flush=True)
        require_primary_match()
    if command in ["supplementary", "all"]:
        from vale3repro.evaluation import supplementary
        from vale3repro.analysis import diagnostics

        supplementary.main()
        diagnostics.main()
    if command in ["distribution", "all"]:
        from vale3repro.analysis import distribution

        distribution.main()
    if command in ["exploratory", "all"]:
        from vale3repro.evaluation import exploratory

        exploratory.main()
    if command in ["tables", "all"]:
        from vale3repro import tables

        tables.main()
    if command in ["figures", "all"]:
        from vale3repro import figures

        figures.main()
    if command == "collect":
        from vale3repro.collect.live import collect

        collect()
    if command == "rebuild-live":
        from vale3repro.collect.live import rebuild_live

        rebuild_live()
    if command in ["check", "all"]:
        require_all_match()
    if command == "all":
        elapsed = time.perf_counter() - started
        record = {
            "elapsed_seconds": elapsed,
            "platform": platform.system(),
            "python": platform.python_version(),
            "processor": platform.processor(),
            "canonical": config.CANONICAL,
            "within_15_minutes": elapsed < 900,
        }
        (config.OUTPUT / "runtime.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Offline pipeline completed in {elapsed:.2f} seconds")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(1)
