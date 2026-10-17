"""Run the three fixed, supplementary VALE3 analyses once.

The look-ahead feature is deliberately illegal: it uses the peer miners' return
from the target month, which is unavailable at the preceding decision date.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vale3repro import config
from vale3repro.evaluation import protocol


ROOT = config.ROOT
OUT = config.OUTPUT / "supplementary"
DATA = config.DATASET
PREDICTIONS = config.REPRODUCED / "predictions.csv"
METRICS = config.REPRODUCED / "metrics.csv"
MIN_TRAIN = config.MIN_TRAIN
THROUGH = config.STUDY["study"]["retrospect_through"]
BLOCK_LENGTHS = tuple(config.STUDY["inference"]["block_lengths"])
BOOTSTRAP_N = config.STUDY["inference"]["bootstrap_resamples"]
BOOTSTRAP_SEED = config.BOOTSTRAP_SEED
SIMULATION_N = config.STUDY["inference"]["simulation_replicates"]
SIMULATION_SEED = config.SIMULATION_SEED
RHO2 = tuple(config.STUDY["inference"]["strengths"])
FEATURE = "peer_miner_return_1m"
ILLEGAL_FEATURE = "peer_return_same_month_as_target"
ELIGIBILITY = [
    FEATURE,
    "operating_margin_ttm",
    "cash_flow_to_assets_ttm",
    "revenue_growth_yoy",
    "next_month_return",
    "label_available_at",
    "decision_date",
]


def load_frozen():
    return protocol


def read_inputs():
    for path in (DATA, PREDICTIONS, METRICS):
        if not path.is_file():
            raise FileNotFoundError(path)
    data = pd.read_csv(
        DATA, parse_dates=["month", "decision_date", "label_available_at"]
    )
    saved_predictions = pd.read_csv(PREDICTIONS, parse_dates=["month"])
    saved_metrics = pd.read_csv(METRICS)
    if data.month.duplicated().any():
        raise ValueError("The monthly dataset has duplicate months")
    return (
        data.sort_values("month").reset_index(drop=True),
        saved_predictions,
        saved_metrics,
    )


def windows(eligible: pd.DataFrame):
    """Exact decision/label rule of the frozen expanding evaluation."""
    cut = eligible[eligible.month.dt.to_period("M") <= pd.Period(THROUGH, freq="M")]
    for row in cut.itertuples():
        train = cut[
            (cut.decision_date < row.decision_date)
            & (cut.label_available_at <= row.decision_date)
        ]
        if len(train) >= MIN_TRAIN:
            yield row, train


def evaluate_feature(
    eligible: pd.DataFrame, feature: str, frozen
) -> tuple[dict, pd.DataFrame]:
    records = []
    for row, train in windows(eligible):
        mean = float(train.next_month_return.mean())
        std = float(train.next_month_return.std(ddof=1))
        if std <= 0:
            raise ValueError("Zero training-return variance")
        candidate = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        candidate.fit(train[[feature]], train.next_month_return)
        item = eligible[eligible.month.eq(row.month)]
        predicted = float(candidate.predict(item[[feature]])[0])
        records.append(
            dict(
                month=row.month,
                decision_date=row.decision_date,
                actual=float(row.next_month_return),
                predicted=predicted,
                baseline=mean,
                actual_class=frozen.bucket(row.next_month_return, mean, std),
                predicted_class=frozen.bucket(predicted, mean, std),
                train_n=len(train),
                train_label_max=train.label_available_at.max(),
            )
        )
    frame = pd.DataFrame(records)
    if frame.empty or (frame.train_label_max > frame.decision_date).any():
        raise ValueError("No valid out-of-sample forecasts or target-date leakage")
    metrics = frozen.score(frame)
    return metrics, frame


def leakage(data: pd.DataFrame, frozen):
    # Shift on the full monthly dataset before selecting complete rows. The shifted
    # value is from the target month, so this is an intentionally invalid predictor.
    shifted = data.assign(**{ILLEGAL_FEATURE: data[FEATURE].shift(-1)})
    common = shifted.dropna(subset=ELIGIBILITY).copy()
    illegal = common.dropna(subset=[ILLEGAL_FEATURE]).copy()
    removed = len(common) - len(illegal)
    if removed != 1:
        raise ValueError(f"Expected one missing shifted peer return; found {removed}")
    legal_metrics, legal_predictions = evaluate_feature(illegal, FEATURE, frozen)
    expected = -0.019445622902081405
    if len(legal_predictions) != 82 or abs(legal_metrics["r2_os"] - expected) > 1e-4:
        raise ValueError(f"Frozen R²_OS reproduction failed: {legal_metrics['r2_os']}")
    illegal_metrics, illegal_predictions = evaluate_feature(
        illegal, ILLEGAL_FEATURE, frozen
    )
    if len(illegal_predictions) != len(legal_predictions):
        raise ValueError(
            "Look-ahead and legitimate forecasts do not use the same months"
        )

    def result(name, feature, metrics):
        return dict(
            condition=name,
            feature=feature,
            removed_for_shift=removed,
            n=metrics["n"],
            mae=metrics["mae"],
            rmse=metrics["rmse"],
            r2_os=metrics["r2_os"],
            cw_t=metrics["cw_t"],
            cw_p_one_sided=metrics["cw_p_one_sided"],
            gate_approved=bool(
                metrics["r2_os"] > 0 and metrics["cw_p_one_sided"] < 0.05
            ),
        )

    summary = pd.DataFrame(
        [
            result("Available at decision", FEATURE, legal_metrics),
            result(
                "Same month as target (look-ahead)", ILLEGAL_FEATURE, illegal_metrics
            ),
        ]
    )
    forecasts = pd.concat(
        [
            legal_predictions.assign(condition="Available at decision"),
            illegal_predictions.assign(condition="Same month as target (look-ahead)"),
        ],
        ignore_index=True,
    )
    return summary, forecasts


def bootstrap(saved_predictions: pd.DataFrame, saved_metrics: pd.DataFrame):
    retro = saved_predictions[saved_predictions.period.eq("retrospective")]
    reference = saved_metrics[saved_metrics.period.eq("retrospective")]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for block, model in (
        ("P", "Ridge"),
        ("P", "Forest"),
        ("PF", "Ridge"),
        ("PF", "Forest"),
    ):
        group = retro[(retro.block == block) & (retro.model == model)].sort_values(
            "month"
        )
        match = reference[(reference.block == block) & (reference.model == model)]
        if len(group) != 82 or len(match) != 1 or group.month.duplicated().any():
            raise ValueError(f"Unexpected saved sample for {block} / {model}")
        eb2 = (group.actual.to_numpy() - group.baseline.to_numpy()) ** 2
        em2 = (group.actual.to_numpy() - group.predicted.to_numpy()) ** 2
        point = float(1 - em2.sum() / eb2.sum())
        if abs(point - float(match.r2_os.iloc[0])) > 1e-10:
            raise ValueError(f"Saved R²_OS mismatch for {block} / {model}: {point}")
        output = dict(block=block, model=model, n=len(group), r2_os=point)
        for length in BLOCK_LENGTHS:
            starts = rng.integers(
                0, len(group), size=(BOOTSTRAP_N, int(np.ceil(len(group) / length)))
            )
            indices = ((starts[:, :, None] + np.arange(length)) % len(group)).reshape(
                BOOTSTRAP_N, -1
            )[:, : len(group)]
            ratios = 1 - em2[indices].sum(axis=1) / eb2[indices].sum(axis=1)
            low, high = np.quantile(ratios, [0.025, 0.975])
            output[f"ci95_block{length}_low"] = float(low)
            output[f"ci95_block{length}_high"] = float(high)
        rows.append(output)
    return pd.DataFrame(rows)


def precompute_windows(eligible: pd.DataFrame):
    """Precompute fixed one-feature Ridge geometry; labels change by replication."""
    rows = []
    x = eligible[FEATURE].to_numpy(dtype=float)
    for row, train in windows(eligible):
        test_index = int(eligible.index[eligible.month.eq(row.month)][0])
        train_indices = eligible.index[eligible.month.isin(train.month)].to_numpy()
        xt = x[train_indices]
        mean = xt.mean()
        scale = xt.std(ddof=0)
        if scale == 0:
            scale = 1.0
        z = (xt - mean) / scale
        z_test = (x[test_index] - mean) / scale
        rows.append((test_index, train_indices, z, z_test))
    if len(rows) != 82:
        raise ValueError(f"Expected 82 evaluation months, found {len(rows)}")
    return rows


def closed_form_forecasts(target: np.ndarray, geometry):
    actual, predicted, baseline = [], [], []
    for test_index, train_indices, z, z_test in geometry:
        y_train = target[train_indices]
        mean = y_train.mean()
        coefficient = z @ (y_train - mean) / (z @ z + 1.0)
        actual.append(target[test_index])
        predicted.append(mean + coefficient * z_test)
        baseline.append(mean)
    return np.asarray(actual), np.asarray(predicted), np.asarray(baseline)


def wilson(successes: int, count: int):
    z = 1.959963984540054
    p = successes / count
    denom = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denom
    radius = z * np.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denom
    return float(center - radius), float(center + radius)


def operating_characteristic(data: pd.DataFrame, frozen):
    eligible = (
        data.dropna(subset=ELIGIBILITY)
        .sort_values("decision_date")
        .reset_index(drop=True)
    )
    geometry = precompute_windows(eligible)
    x = eligible[FEATURE].to_numpy(dtype=float)
    y = eligible.next_month_return.to_numpy(dtype=float)
    actual, predicted, baseline = closed_form_forecasts(y, geometry)
    actual_r2 = float(
        1 - np.square(actual - predicted).sum() / np.square(actual - baseline).sum()
    )
    if abs(actual_r2 - (-0.019445622902081405)) > 1e-6:
        raise ValueError(f"Closed-form Ridge failed frozen validation: {actual_r2}")
    # Standardization below generates synthetic data only; the evaluation windows
    # and features retain their point-in-time chronology.
    zx = (x - x.mean()) / x.std(ddof=1)
    mu_y, sd_y = y.mean(), y.std(ddof=1)
    zy = (y - mu_y) / sd_y
    raw = []
    for strength_index, rho2 in enumerate(RHO2):
        rho = np.sqrt(rho2)
        for replication in range(1, SIMULATION_N + 1):
            rng = np.random.default_rng(
                np.random.SeedSequence([SIMULATION_SEED, strength_index, replication])
            )
            noise = rng.permutation(zy)
            synthetic = mu_y + sd_y * (rho * zx + np.sqrt(1 - rho2) * noise)
            observed, forecast, mean = closed_form_forecasts(synthetic, geometry)
            r2 = float(
                1
                - np.square(observed - forecast).sum()
                / np.square(observed - mean).sum()
            )
            adjusted = (
                np.square(observed - mean)
                - np.square(observed - forecast)
                + np.square(forecast - mean)
            )
            cw_t, cw_p = frozen.nw_one_sided_p(adjusted, lag=3)
            approved = bool(r2 > 0 and np.isfinite(cw_p) and cw_p < 0.05)
            raw.append(
                dict(
                    rho2=rho2,
                    replication=replication,
                    r2_os=r2,
                    cw_t=cw_t,
                    cw_p_one_sided=cw_p,
                    gate_approved=approved,
                )
            )
    raw_frame = pd.DataFrame(raw)
    summary = []
    for rho2, group in raw_frame.groupby("rho2", sort=True):
        passed = int(group.gate_approved.sum())
        low, high = wilson(passed, len(group))
        summary.append(
            dict(
                rho2=rho2,
                replications=len(group),
                approvals=passed,
                approval_rate=passed / len(group),
                wilson95_low=low,
                wilson95_high=high,
                median_r2_os=float(group.r2_os.median()),
            )
        )
    return pd.DataFrame(summary), raw_frame, actual_r2


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data, saved_predictions, saved_metrics = read_inputs()
    frozen = load_frozen()
    leakage_summary, leakage_forecasts = leakage(data, frozen)
    bootstrap_summary = bootstrap(saved_predictions, saved_metrics)
    power_summary, power_raw, validated_r2 = operating_characteristic(data, frozen)
    OUT.mkdir(parents=True, exist_ok=True)
    leakage_summary.to_csv(OUT / "leakage.csv", index=False)
    leakage_forecasts.to_csv(OUT / "leakage_predictions.csv", index=False)
    bootstrap_summary.to_csv(OUT / "r2os_bootstrap.csv", index=False)
    power_summary.to_csv(OUT / "gate_operating_characteristic.csv", index=False)
    power_raw.to_csv(OUT / "gate_simulation_raw.csv", index=False)
    manifest = dict(
        dataset_sha256=sha256(DATA),
        predictions_sha256=sha256(PREDICTIONS),
        metrics_sha256=sha256(METRICS),
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        min_training_months=MIN_TRAIN,
        evaluation_through=THROUGH,
        model="StandardScaler + Ridge(alpha=1.0)",
        bootstrap=dict(
            method="circular moving blocks, paired squared errors",
            block_lengths=BLOCK_LENGTHS,
            resamples=BOOTSTRAP_N,
            seed=BOOTSTRAP_SEED,
        ),
        simulation=dict(
            rho2=RHO2,
            replications_per_strength=SIMULATION_N,
            seed_base=SIMULATION_SEED,
            seed_scheme="SeedSequence([2027, strength_index, replication])",
            standard_deviation_ddof=1,
            validated_real_data_r2_os=validated_r2,
        ),
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Leakage\n", leakage_summary.to_string(index=False))
    print("Bootstrap\n", bootstrap_summary.to_string(index=False))
    print("Gate operating characteristic\n", power_summary.to_string(index=False))


if __name__ == "__main__":
    main()
