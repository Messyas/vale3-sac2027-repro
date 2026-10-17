"""Reconstruct current public data separately from the frozen snapshot."""

from datetime import datetime, timezone
import json
import sys
import numpy as np
import pandas as pd
from vale3repro import config
from vale3repro.collect import cvm, fred, yahoo
from vale3repro.dataset import build as dataset
from vale3repro.evaluation import primary


def collect():
    raw = config.OUTPUT / "live/raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "sources": []}
    target = raw.parent / "MANIFEST.json"
    try:
        for collector in [yahoo.collect, fred.collect, cvm.collect]:
            manifest["sources"].extend(collector(raw))
            target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        manifest["status"] = "complete"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return raw


def difference_report(snapshot, live):
    left, right = snapshot.set_index("month"), live.set_index("month")
    index = left.index.union(right.index)
    left, right = left.reindex(index), right.reindex(index)
    changed = np.zeros(len(index), dtype=bool)
    rows = []
    for column in sorted(left.columns.union(right.columns)):
        a = left[column] if column in left else pd.Series(index=index, dtype=float)
        b = right[column] if column in right else pd.Series(index=index, dtype=float)
        different = ~(a.eq(b) | (a.isna() & b.isna()))
        changed |= different.to_numpy()
        if different.any():
            delta = (
                (pd.to_numeric(a, errors="coerce") - pd.to_numeric(b, errors="coerce"))
                .abs()
                .dropna()
            )
            rows.append(
                dict(
                    column=column,
                    changed_rows=int(different.sum()),
                    maximum_absolute_difference=None
                    if delta.empty
                    else float(delta.max()),
                )
            )
    return int(changed.sum()), pd.DataFrame(
        rows, columns=["column", "changed_rows", "maximum_absolute_difference"]
    )


def rebuild_live():
    raw = collect()
    processed = config.OUTPUT / "live/processed"
    old_raw, old_out, previous = dataset.RAW, dataset.OUT, sys.argv
    try:
        sys.argv = [
            "build",
            "--offline",
            "--raw-dir",
            str(raw),
            "--output-dir",
            str(processed),
        ]
        dataset.main()
    finally:
        dataset.RAW, dataset.OUT, sys.argv = old_raw, old_out, previous
    changed, columns = difference_report(
        pd.read_csv(config.DATASET), pd.read_csv(processed / "dataset.csv")
    )
    columns.to_csv(processed.parent / "differences.csv", index=False)
    old_dataset = config.DATASET
    try:
        config.DATASET = processed / "dataset.csv"
        metrics = primary.main(output=processed.parent / "primary")
    finally:
        config.DATASET = old_dataset
    lines = [
        "# Live reconstruction differences",
        "",
        f"Changed rows: {changed}",
        "",
        "| Column | Changed rows | Maximum absolute difference |",
        "|---|---:|---:|",
    ]
    for row in columns.itertuples():
        maximum = "n/a" if pd.isna(row.maximum_absolute_difference) else str(row.maximum_absolute_difference)
        lines.append(f"| {row.column} | {row.changed_rows} | {maximum} |")
    lines.extend(
        ["", "## Table 3 with current inputs", "", metrics.to_string(index=False), ""]
    )
    (processed.parent / "DIFF.md").write_text("\n".join(lines), encoding="utf-8")
