"""Compare computed values with the literal numbers supplied for the paper."""

import csv
import hashlib
import json

import pandas as pd

from vale3repro import config

TOLERANCE = 1e-4


def snapshot_integrity():
    manifest = json.loads(
        (config.ROOT / "data/MANIFEST.json").read_text(encoding="utf-8")
    )
    rows = []
    for name, reference in manifest["files"].items():
        if not name.startswith("data/raw/"):
            continue
        path = config.ROOT / "data/snapshot" / name.removeprefix("data/raw/")
        obtained = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(
            {
                "file": path.relative_to(config.ROOT).as_posix(),
                "expected": reference["sha256"],
                "obtained": obtained,
                "bytes": path.stat().st_size,
                "passed": obtained == reference["sha256"]
                and path.stat().st_size == reference["bytes"],
            }
        )
    declared = {row["file"] for row in rows}
    actual = {
        p.relative_to(config.ROOT).as_posix()
        for p in (config.ROOT / "data/snapshot").rglob("*")
        if p.is_file()
    }
    if actual != declared:
        raise ValueError("Snapshot files differ from manifest membership")
    return rows


def primary_numbers():
    metrics = pd.read_csv(config.REPRODUCED / "metrics.csv")
    predictions = pd.read_csv(config.REPRODUCED / "predictions.csv")
    numbers = {}
    columns = [
        "mae",
        "rmse",
        "r2_os",
        "cw_p_one_sided",
        "macro_f1",
        "predicted_sideways",
        "n",
        "cw_p_holm",
    ]
    for row in metrics.itertuples():
        prefix = f"primary.{row.period}.{row.block}.{row.model}"
        for name in columns:
            value = getattr(row, name)
            if pd.notna(value):
                numbers[f"{prefix}.{name}"] = float(value)
        numbers[f"primary.{row.period}.baseline.mae"] = float(row.baseline_mae)
        numbers[f"primary.{row.period}.baseline.rmse"] = float(row.baseline_rmse)
    retro = predictions[
        (predictions.period == "retrospective")
        & (predictions.block == "P")
        & (predictions.model == "Ridge")
    ]
    for k, label in enumerate(["down", "sideways", "up"]):
        numbers[f"primary.actual_classes.{label}"] = int(
            (retro.actual_class == k).sum()
        )
    n_sideways = numbers["primary.actual_classes.sideways"]
    numbers["primary.actual_classes.always_sideways_f1"] = (
        2 * n_sideways / (len(retro) + n_sideways) / 3
    )
    return numbers


def all_numbers():
    numbers = primary_numbers()
    distribution = config.OUTPUT / "distribution/numbers.json"
    if distribution.exists():
        numbers.update(
            {
                "distribution." + k: v
                for k, v in json.loads(distribution.read_text()).items()
            }
        )
    scheme_path = config.OUTPUT / "distribution/schemes.csv"
    if scheme_path.exists():
        for _, row in pd.read_csv(scheme_path).iterrows():
            for i in range(1, 6):
                if pd.notna(row.get(f"class_{i}")):
                    numbers[f"distribution.scheme_probs.{row.scheme}.class_{i}"] = row[
                        f"class_{i}"
                    ]
    folder = config.OUTPUT / "supplementary"
    if (folder / "leakage.csv").exists():
        leakage = pd.read_csv(folder / "leakage.csv")
        for label, row in zip(["legal", "leakage"], leakage.itertuples()):
            for field in ["r2_os", "mae", "cw_p_one_sided"]:
                numbers[f"supplementary.{label}.{field}"] = float(getattr(row, field))
        for row in pd.read_csv(folder / "r2os_bootstrap.csv").itertuples():
            prefix = f"primary.retrospective.{row.block}.{row.model}"
            numbers[prefix + ".ci_low"] = row.ci95_block6_low
            numbers[prefix + ".ci_high"] = row.ci95_block6_high
        for row in pd.read_csv(
            folder / "gate_operating_characteristic.csv"
        ).itertuples():
            label = {
                0.0: "0",
                0.005: "0.005",
                0.01: "0.01",
                0.02: "0.02",
                0.05: "0.05",
                0.1: "0.10",
                0.2: "0.20",
            }[row.rho2]
            numbers[f"supplementary.power.{label}.approval_rate"] = row.approval_rate
            numbers[f"supplementary.power.{label}.replications"] = row.replications
            if row.rho2 == 0:
                numbers["supplementary.power.null.wilson_low"] = row.wilson95_low
                numbers["supplementary.power.null.wilson_high"] = row.wilson95_high
    folder = config.OUTPUT / "diagnostics"
    if (folder / "gate.json").exists():
        for name, metrics in json.loads((folder / "gate.json").read_text()).items():
            for field in ["n", "r2_os", "cw_p_one_sided"]:
                numbers[f"gate.{name}.{field}"] = metrics[field]
        for row in pd.read_csv(folder / "concentration.csv").itertuples():
            numbers["primary.concentration.mean_half_width"] = row.mean_half_width
            numbers[f"primary.concentration.{row.block}.{row.model}.prediction_sd"] = (
                row.prediction_sd
            )
            numbers[
                f"primary.concentration.{row.block}.{row.model}.expected_outside"
            ] = row.expected_outside
        numbers["primary.minimum_detectable_correlation"] = json.loads(
            (folder / "power.json").read_text()
        )["minimum_detectable_correlation"]
    folder = config.OUTPUT / "exploratory"
    if (folder / "regressors/metrics.csv").exists():
        for row in pd.read_csv(folder / "regressors/metrics.csv").itertuples():
            if row.period != "retrospective" or row.model in ["Ridge", "Forest"]:
                continue
            for field in [
                "r2_os",
                "cw_p_one_sided",
                "macro_f1",
                "predicted_sideways",
                "ci_low",
                "ci_high",
            ]:
                numbers[f"exploratory.regressors.{row.block}.{row.model}.{field}"] = (
                    float(getattr(row, field))
                )
    if (folder / "earlier_summary.csv").exists():
        for row in pd.read_csv(folder / "earlier_summary.csv").itertuples():
            if row.block != "full":
                continue
            for field in ["majority_f1", "median_f1", "best_f1"]:
                numbers[f"exploratory.earlier.{row.protocol}.{row.scheme}.{field}"] = (
                    float(getattr(row, field))
                )
        for row in pd.read_csv(folder / "permutation.csv").itertuples():
            for field in ["p", "null_max95", "resamples"]:
                numbers[f"exploratory.permutation.{row.protocol}.{field}"] = float(
                    getattr(row, field)
                )
    return numbers


def publication_tolerance(name, reference):
    if isinstance(reference, int):
        return 0
    if name.startswith("distribution.scheme_probs."):
        return 0.0005
    if name.startswith("exploratory.regressors.PF.MLP.ci_"):
        return 0.005
    if name.startswith("distribution."):
        field = name.rsplit(".", 1)[-1]
        return {
            "mean": 0.00005,
            "std": 0.00005,
            "autocorrelation_lag1": 0.005,
            "skew": 0.005,
            "excess_kurtosis": 0.005,
            "jarque_bera": 0.05,
            "jarque_bera_p": 0.00005,
            "shapiro_w": 0.0005,
            "shapiro_p": 0.00005,
            "down_share": 0.0005,
            "sideways_share": 0.0005,
            "up_share": 0.0005,
            "central_binomial_p": 0.005,
            "student_df": 0.05,
            "student_central_mass": 0.0005,
            "gaussian_cut_variance": 0.005,
            "empirical_cut_variance": 0.005,
            "variance_increase": 0.005,
            "gaussian_se_n72": 0.005,
            "empirical_se_n72": 0.005,
            "phi1": 0.00005,
            "phi2": 0.000005,
            "z75": 0.00005,
            "z95": 0.00005,
            "peer_same_month_corr": 0.0005,
            "peer_next_month_corr": 0.0005,
            "iron_next_month_corr": 0.0005,
            "corr95_band": 0.0005,
        }[field]
    if name.endswith(("mae", "rmse", "gate.retrospective.r2_os", "gate.full.r2_os")):
        return 0.00005
    if name == "primary.minimum_detectable_correlation":
        return 0.005
    if name.startswith("primary.concentration."):
        return 0.05 if name.endswith("expected_outside") else 0.0005
    if name.startswith("exploratory.permutation.") and name.endswith(".p"):
        return 0.00005 if name.endswith("original.p") else 0.0005
    return 0.0005


def comparisons():
    expected = json.loads(
        (config.ROOT / "results/expected/paper_numbers.json").read_text()
    )
    obtained = all_numbers()
    rows = []
    for name, reference in expected.items():
        value = obtained.get(name)
        difference = None if value is None else value - reference
        tolerance = publication_tolerance(name, reference)
        status = (
            "not_run"
            if value is None
            else ("pass" if abs(difference) <= tolerance else "fail")
        )
        if not config.CANONICAL and name.startswith(
            ("exploratory.earlier.", "exploratory.permutation.")
        ):
            status = "noncanonical_sensitivity"
        rows.append(
            dict(
                number=name,
                expected=reference,
                obtained=value,
                difference=difference,
                tolerance=tolerance,
                status=status,
            )
        )
    return rows


def compare_csv(expected, obtained, keys, fields, tolerance=TOLERANCE):
    left = (
        expected.copy() if isinstance(expected, pd.DataFrame) else pd.read_csv(expected)
    )
    right = pd.read_csv(obtained)
    label = "classifiers" if isinstance(expected, pd.DataFrame) else expected.stem
    merged = left.merge(
        right,
        on=keys,
        suffixes=("_expected", "_obtained"),
        validate="one_to_one",
        how="outer",
        indicator=True,
    )
    if not merged._merge.eq("both").all():
        raise ValueError(f"Reference membership mismatch: {label}")
    result = []
    for _, row in merged.iterrows():
        identity = ".".join(str(row[key]) for key in keys)
        for field in fields:
            a, b = row[field + "_expected"], row[field + "_obtained"]
            if pd.isna(a) and pd.isna(b):
                continue
            difference = float(b - a)
            result.append(
                dict(
                    number=label + "." + identity + "." + field,
                    expected=float(a),
                    obtained=float(b),
                    difference=difference,
                    tolerance=tolerance,
                    status="pass" if abs(difference) <= tolerance else "fail",
                )
            )
    return result


def source_comparisons():
    expected = config.ROOT / "results/expected"
    scores = [
        "n",
        "mae",
        "rmse",
        "r2_os",
        "macro_f1",
        "cw_p_one_sided",
        "predicted_sideways",
    ]
    rows = compare_csv(
        expected / "source_primary_metrics.csv",
        config.REPRODUCED / "metrics.csv",
        ["period", "block", "model"],
        scores,
        1e-10,
    )
    for name, keys, fields in [
        ("leakage.csv", ["condition"], ["n", "mae", "rmse", "r2_os", "cw_p_one_sided"]),
        (
            "r2os_bootstrap.csv",
            ["block", "model"],
            [
                "r2_os",
                "ci95_block6_low",
                "ci95_block6_high",
                "ci95_block12_low",
                "ci95_block12_high",
            ],
        ),
        (
            "gate_operating_characteristic.csv",
            ["rho2"],
            [
                "replications",
                "approvals",
                "approval_rate",
                "wilson95_low",
                "wilson95_high",
            ],
        ),
    ]:
        actual = config.OUTPUT / "supplementary" / name
        if actual.exists():
            rows.extend(
                compare_csv(expected / "supplementary" / name, actual, keys, fields)
            )
    actual = config.OUTPUT / "exploratory/regressors/metrics.csv"
    if actual.exists():
        rows.extend(
            compare_csv(
                expected / "exploratory/regressors.csv",
                actual,
                ["period", "block", "model"],
                scores + ["ci_low", "ci_high"],
            )
        )
    actual = config.OUTPUT / "exploratory/classifiers.csv"
    if actual.exists():
        reference = pd.read_csv(expected / "exploratory/classifiers.csv")
        reference["scheme"] = reference.scheme.map(
            dict(
                zip(
                    reference.scheme.drop_duplicates(),
                    config.STUDY["exploratory"]["classifier_schemes"],
                )
            )
        )
        reference["block"] = reference.vars.map(
            {"C (13 vars)": "full", "R (peer only)": "peer"}
        )
        reference = reference.rename(columns={"macroF1": "macro_f1", "acc": "accuracy"})
        rows.extend(
            compare_csv(
                reference,
                actual,
                ["protocol", "scheme", "block", "model"],
                ["macro_f1", "accuracy"],
                1e-10,
            )
        )

    if not config.CANONICAL:
        for row in rows:
            if row["number"].startswith("classifiers."):
                row["status"] = "noncanonical_sensitivity"
    return rows


def write_comparison():
    rows = comparisons()
    out = config.OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    for name, items in [
        ("comparison", rows),
        ("source_comparison", source_comparisons()),
    ]:
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
        (out / (name + ".json")).write_text(
            json.dumps(items, indent=2) + "\n", encoding="utf-8"
        )
    return rows


def require_primary_match():
    rows = source_comparisons()
    failures = [
        row
        for row in rows
        if row["number"].startswith("source_primary_metrics.")
        and row["status"] == "fail"
    ]
    if failures:
        raise ValueError(f"Full-precision primary comparison failed: {len(failures)}")


def require_all_match():
    rows = write_comparison()
    failures = [
        row
        for row in [*rows, *source_comparisons()]
        if row["status"] in ["fail", "not_run"]
    ]
    if failures:
        raise ValueError(
            f"Reproduction comparison failed for {len(failures)} values. See results/output/comparison.csv and source_comparison.csv."
        )
    if not config.CANONICAL:
        config.require_canonical_comparison()
    print(
        f"Publication comparisons: {sum(r['status'] == 'pass' for r in rows)} pass; 0 fail"
    )
