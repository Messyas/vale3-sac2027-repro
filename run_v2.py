"""Entry point for the v2 multi-asset, sequential-gate, and economic-evaluation pipeline."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "collect",
            "dataset",
            "volatility",
            "simulations",
            "models",
            "backtest",
            "artifacts",
            "all",
        ],
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    t0 = time.perf_counter()

    if args.stage in ("collect", "all"):
        from vale3repro.v2 import collect
        collect.main(refresh=args.refresh)
    if args.stage in ("dataset", "all"):
        from vale3repro.v2 import dataset
        dataset.main()
    if args.stage in ("volatility", "all"):
        from vale3repro.v2 import volatility
        volatility.main()
    if args.stage in ("simulations", "all"):
        from vale3repro.v2 import simulations
        simulations.main()
    if args.stage in ("models", "all"):
        from vale3repro.v2 import models
        models.main()
    if args.stage in ("backtest", "all"):
        from vale3repro.v2 import backtest
        backtest.main()
    if args.stage in ("artifacts", "all"):
        from vale3repro.v2 import tables_and_figures
        tables_and_figures.main()

    print(f"Stage '{args.stage}' completed in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

