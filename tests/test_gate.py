"""Verify gate decisions on deterministic synthetic series and unknown labels."""

import numpy as np
import pandas as pd

from vale3repro import config, gate
from vale3repro.evaluation.exploratory import vector_macro_f1
from sklearn.metrics import f1_score


def synthetic(signal):
    rng = np.random.default_rng(config.SIMULATION_SEED)
    n = 180
    x = rng.normal(size=n)
    y = 0.2 * x + 0.005 * rng.normal(size=n) if signal else rng.normal(size=n)
    dates = pd.date_range("2000-01-31", periods=n + 1, freq="ME")
    return pd.DataFrame(
        dict(
            month=dates[:-1],
            decision_date=dates[:-1],
            label_available_at=dates[1:],
            peer_miner_return_1m=x,
            next_month_return=y,
            operating_margin_ttm=np.ones(n),
            cash_flow_to_assets_ttm=np.ones(n),
            revenue_growth_yoy=np.ones(n),
        )
    )


def test_gate_rejects_noise():
    summary, _ = gate.evaluate(synthetic(False), None)
    assert not summary["approved"]


def test_gate_approves_strong_signal():
    summary, _ = gate.evaluate(synthetic(True), None)
    assert summary["approved"]


def test_unknown_target_does_not_change_current_prediction():
    data = synthetic(True)
    data.loc[98, "label_available_at"] = data.loc[104, "decision_date"]
    _, before = gate.evaluate(data, None)
    changed = data.copy()
    changed.loc[98, "next_month_return"] = 1000000
    _, after = gate.evaluate(changed, None)
    date = data.loc[100, "decision_date"]
    assert (
        before.loc[before.decision_date == date, "predicted"].iloc[0]
        == after.loc[after.decision_date == date, "predicted"].iloc[0]
    )
    assert (before.train_label_max <= before.decision_date).all()


def test_no_approved_model_returns_no_signal_and_wait():
    assert gate.decision([]) == {"mode": "no_signal", "action": "wait"}


def test_vectorized_f1_matches_sklearn_for_missing_classes():
    labels = np.array([[0, 0, 1, 1, 2, 2], [0, 1, 2, 0, 1, 2], [1, 1, 1, 1, 1, 1]])
    predicted = np.array([0, 1, 1, 1, 1, 1])
    actual = vector_macro_f1(labels, predicted, 3)
    expected = [
        f1_score(row, predicted, labels=[0, 1, 2], average="macro", zero_division=0)
        for row in labels
    ]
    np.testing.assert_allclose(actual, expected, atol=1e-15)
