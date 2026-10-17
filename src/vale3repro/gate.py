"""Expanding-window promotion rule for the peer-miner Ridge model."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vale3repro import config
from vale3repro.evaluation.protocol import bucket, score

FEATURE = "peer_miner_return_1m"
TARGET = "next_month_return"
ELIGIBILITY = ["operating_margin_ttm", "cash_flow_to_assets_ttm", "revenue_growth_yoy"]


def evaluate(data: pd.DataFrame, through_month: str | None = "2025-12"):
    """Return gate metrics and audited monthly forecasts."""
    required = [FEATURE, *ELIGIBILITY, TARGET, "label_available_at", "decision_date"]
    missing = set(required).difference(data.columns)
    if missing:
        raise ValueError(f"Gate input columns missing: {sorted(missing)}")
    eligible = data.dropna(subset=required).sort_values("decision_date").copy()
    if eligible.month.duplicated().any():
        raise ValueError("Monthly dataset contains duplicates")
    if through_month is not None:
        eligible = eligible[
            eligible.month.dt.to_period("M") <= pd.Period(through_month, freq="M")
        ]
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
        item = eligible[eligible.month.eq(row.month)]
        model = make_pipeline(
            StandardScaler(), Ridge(alpha=config.STUDY["models"]["ridge_alpha"])
        )
        model.fit(train[[FEATURE]], train[TARGET])
        predicted = float(model.predict(item[[FEATURE]])[0])
        forecasts.append(
            dict(
                month=row.month,
                decision_date=row.decision_date,
                actual=float(row.next_month_return),
                predicted=predicted,
                baseline=mean,
                actual_class=bucket(row.next_month_return, mean, std),
                predicted_class=bucket(predicted, mean, std),
                train_n=len(train),
                train_label_max=train.label_available_at.max(),
            )
        )
    frame = pd.DataFrame(forecasts)
    if frame.empty:
        raise ValueError("No gate forecasts after 72 prior labeled observations")
    metrics = score(frame)
    metrics = {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in metrics.items()
    }
    approved = bool(
        metrics["r2_os"] > 0
        and np.isfinite(metrics["cw_p_one_sided"])
        and metrics["cw_p_one_sided"] < 0.05
    )
    summary = {
        "approved": approved,
        "status": "approved" if approved else "rejected",
        "reason": (
            "R2_OS > 0 and Clark-West HAC(3) p < 0.05"
            if approved
            else "Gate requires R2_OS > 0 and Clark-West HAC(3) p < 0.05"
        ),
        "through_month": through_month or str(frame.month.max().to_period("M")),
        "last_decision_date": str(frame.decision_date.max().date()),
        **metrics,
    }
    return summary, frame


def decision(approved_models):
    """Return the safe decision mode when the registry has no approved model."""
    if not approved_models:
        return {"mode": "no_signal", "action": "wait"}
    return {"mode": "signal", "model": approved_models[0]}
