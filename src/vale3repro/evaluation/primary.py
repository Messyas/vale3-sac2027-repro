"""Reproduce the four prespecified expanding-window evaluations."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vale3repro import config
from vale3repro.evaluation.protocol import bucket, holm, score

FEATURES = {
    "P": ["peer_miner_return_1m"],
    "PF": [
        "peer_miner_return_1m",
        "operating_margin_ttm",
        "cash_flow_to_assets_ttm",
        "revenue_growth_yoy",
    ],
}
MODELS = {
    "Ridge": lambda: make_pipeline(
        StandardScaler(), Ridge(alpha=config.STUDY["models"]["ridge_alpha"])
    ),
    "Forest": lambda: RandomForestRegressor(
        n_estimators=config.STUDY["models"]["forest_trees"],
        max_depth=config.STUDY["models"]["forest_depth"],
        min_samples_leaf=config.STUDY["models"]["forest_min_leaf"],
        random_state=config.FOREST_SEED,
        n_jobs=config.STUDY["runtime"]["forest_jobs"],
    ),
}


def main(models=None, output=None):
    """Write regenerated predictions and metrics to the primary output directory."""
    out = output or config.REPRODUCED
    models = models or MODELS
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(
        config.DATASET,
        parse_dates=[
            "month",
            "decision_date",
            "label_available_at",
            "fundamentals_reference_period",
        ],
    )
    required = FEATURES["PF"] + [
        "next_month_return",
        "label_available_at",
        "decision_date",
    ]
    eligible = data.dropna(subset=required).sort_values("decision_date").copy()
    if eligible.month.duplicated().any():
        raise ValueError("Monthly dataset contains duplicates")
    excluded = data[data[required].isna().any(axis=1)][["month"] + required]
    excluded.to_csv(out / "excluded_months.csv", index=False)
    forecasts = []
    for row in eligible.itertuples():
        train = eligible[
            (eligible.decision_date.lt(row.decision_date))
            & (eligible.label_available_at.le(row.decision_date))
        ]
        if len(train) < config.MIN_TRAIN:
            continue
        mean = float(train.next_month_return.mean())
        std = float(train.next_month_return.std(ddof=1))
        if std <= 0:
            raise ValueError("Zero training return variance")
        actual_class = bucket(row.next_month_return, mean, std)
        majority = int(
            pd.Series([bucket(v, mean, std) for v in train.next_month_return])
            .value_counts()
            .idxmax()
        )
        item = eligible[eligible.month.eq(row.month)]
        for block, features in FEATURES.items():
            for model_name, factory in models.items():
                regressor = factory()
                regressor.fit(train[features], train.next_month_return)
                prediction = float(regressor.predict(item[features])[0])
                forecasts.append(
                    dict(
                        month=row.month,
                        decision_date=row.decision_date,
                        period="retrospective"
                        if row.month.year <= 2025
                        else "2026_check",
                        block=block,
                        model=model_name,
                        actual=row.next_month_return,
                        predicted=prediction,
                        baseline=mean,
                        actual_class=actual_class,
                        predicted_class=bucket(prediction, mean, std),
                        majority_class=majority,
                        train_n=len(train),
                        train_label_max=train.label_available_at.max(),
                        fundamentals_reference_period=row.fundamentals_reference_period,
                        fundamentals_age_days=row.fundamentals_age_days,
                    )
                )
    predictions = pd.DataFrame(forecasts)
    if predictions.empty:
        raise ValueError("No forecast months after 72 observations")
    predictions.to_csv(out / "predictions.csv", index=False)
    metrics = []
    for (period, block, model), group in predictions.groupby(
        ["period", "block", "model"]
    ):
        metrics.append(dict(period=period, block=block, model=model, **score(group)))
    metrics = pd.DataFrame(metrics).sort_values(["period", "block", "model"])
    retrospective = metrics.period.eq("retrospective")
    metrics["cw_p_holm"] = np.nan
    if set(models) == set(MODELS):
        metrics.loc[retrospective, "cw_p_holm"] = holm(
            metrics.loc[retrospective, "cw_p_one_sided"].tolist()
        )
    metrics.loc[~retrospective, "cw_p_holm"] = np.nan
    metrics["descriptive_criterion_met"] = (metrics.r2_os > 0) & (
        metrics.cw_p_holm < 0.05
    )
    metrics.to_csv(out / "metrics.csv", index=False)
    coverage = (
        data.assign(year=data.month.dt.year)
        .groupby("year")
        .agg(
            months=("month", "count"),
            peer_complete=("peer_miner_return_1m", "count"),
            fundamentals_complete=("operating_margin_ttm", "count"),
            age_median_days=("fundamentals_age_days", "median"),
        )
    )
    coverage.to_csv(out / "coverage_by_year.csv")
    manifest = {
        "dataset_sha256": hashlib.sha256(config.DATASET.read_bytes()).hexdigest(),
        "retrospective_months": int(
            predictions[predictions.period.eq("retrospective")].month.nunique()
        ),
        "check_2026_months": int(
            predictions[predictions.period.eq("2026_check")].month.nunique()
        ),
        "candidate_count": 4,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return metrics


if __name__ == "__main__":
    print(main().to_string(index=False))
