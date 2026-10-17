"""Report primary forecast concentration and the single-candidate gate."""

import json

import numpy as np
import pandas as pd
from scipy import stats

from vale3repro import config, gate
from vale3repro.evaluation.primary import FEATURES


def main():
    data = pd.read_csv(
        config.DATASET, parse_dates=["month", "decision_date", "label_available_at"]
    )
    eligible = data.dropna(subset=FEATURES["PF"] + ["next_month_return"])
    predictions = pd.read_csv(
        config.REPRODUCED / "predictions.csv", parse_dates=["month"]
    )
    retro = predictions[predictions.period == "retrospective"]
    concentration = []
    band_records = []
    for (block, model), group in retro.groupby(["block", "model"], sort=False):
        widths = []
        for row in group.itertuples():
            current = eligible[eligible.month == row.month].iloc[0]
            train = eligible[
                (eligible.decision_date < current.decision_date)
                & (eligible.label_available_at <= current.decision_date)
            ]
            mean, sd = (
                train.next_month_return.mean(),
                train.next_month_return.std(ddof=1),
            )
            half = config.STUDY["inference"]["cutoff"] * sd
            widths.append(half)
            band_records.append(
                dict(
                    month=row.month,
                    block=block,
                    model=model,
                    mean=mean,
                    lower=mean - half,
                    upper=mean + half,
                )
            )
        deviation_sd = float((group.predicted - group.baseline).std(ddof=1))
        expected = float((2 * stats.norm.sf(np.array(widths) / deviation_sd)).sum())
        concentration.append(
            dict(
                block=block,
                model=model,
                mean_half_width=float(np.mean(widths)),
                prediction_sd=deviation_sd,
                expected_outside=expected,
                observed_outside=int((group.predicted_class != 1).sum()),
            )
        )
    out = config.OUTPUT / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(concentration).to_csv(out / "concentration.csv", index=False)
    pd.DataFrame(band_records).to_csv(out / "bands.csv", index=False)
    gates = {}
    for name, through in [
        ("retrospective", config.STUDY["study"]["retrospect_through"]),
        ("full", None),
    ]:
        summary, forecasts = gate.evaluate(data, through)
        gates[name] = summary
        forecasts.to_csv(out / f"gate_{name}_predictions.csv", index=False)
    (out / "gate.json").write_text(json.dumps(gates, indent=2) + "\n", encoding="utf-8")
    alpha = 0.05 / 4
    detect = float(
        np.tanh(
            (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(0.8))
            / np.sqrt(len(retro) / 4 - 3)
        )
    )
    (out / "power.json").write_text(
        json.dumps({"minimum_detectable_correlation": detect}, indent=2) + "\n",
        encoding="utf-8",
    )
    return concentration
