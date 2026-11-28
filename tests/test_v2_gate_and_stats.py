"""Unit tests for v2 statistical tests (Eq. 7 sign), unified Holm gate, sequential e-process, and backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vale3repro.v2 import V2_PROCESSED
from vale3repro.v2.backtest import simulate_long_only
from vale3repro.v2.stats import (
    bh_adjust,
    clark_west_series,
    cw_eprocess,
    evaluate_family_gate,
    holm_adjust,
    newey_west_one_sided,
    obrien_fleming_spending,
    r2_os,
)


def test_clark_west_equation7_exact_positive_adjustment_identity():
    """Verify Eq. (7) adds +(yhat - ybar)^2 and equals 2*(y - ybar)*(yhat - ybar)."""
    rng = np.random.default_rng(42)
    y = rng.normal(0.01, 0.10, size=100)
    ybar = np.full(100, 0.01)
    yhat = ybar + rng.normal(0.0, 0.03, size=100)

    cw_plus = clark_west_series(y, yhat, ybar)
    exact_identity = 2.0 * (y - ybar) * (yhat - ybar)
    bracket_form = np.square(y - ybar) - (np.square(y - yhat) - np.square(ybar - yhat))
    wrong_minus = np.square(y - ybar) - np.square(y - yhat) - np.square(yhat - ybar)

    np.testing.assert_allclose(cw_plus, exact_identity, atol=1e-14)
    np.testing.assert_allclose(cw_plus, bracket_form, atol=1e-14)
    assert np.all(cw_plus > wrong_minus), "Adjustment term must be strictly added, not subtracted"


def test_holm_and_bh_adjustments():
    raw = [0.01, 0.04, 0.03, 0.20]
    h = holm_adjust(raw)
    # Ordered: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> monotonic max=0.09, 0.20*1=0.20
    np.testing.assert_allclose(h, [0.04, 0.09, 0.09, 0.20], atol=1e-12)
    bh = bh_adjust(raw)
    # Ordered: 0.20*4/4=0.20, 0.04*4/3=0.0533, 0.03*4/2=0.06->min=0.0533, 0.01*4/1=0.04
    np.testing.assert_allclose(bh, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.20], atol=1e-12)


def test_unified_family_gate_enforces_holm():
    rows = [
        {"model": "A", "r2_os": 0.02, "cw_p_one_sided": 0.02, "e_value_final": 5.0},
        {"model": "B", "r2_os": -0.01, "cw_p_one_sided": 0.50, "e_value_final": 0.8},
        {"model": "C", "r2_os": 0.01, "cw_p_one_sided": 0.40, "e_value_final": 1.0},
        {"model": "D", "r2_os": -0.05, "cw_p_one_sided": 0.80, "e_value_final": 0.5},
    ]
    out = evaluate_family_gate(rows, alpha=0.05)
    # Model A passes unadjusted (0.02 < 0.05) but fails 4-candidate Holm (0.02 * 4 = 0.08 >= 0.05)
    assert out[0]["gate_single_approved"] is True
    assert out[0]["gate_holm_approved"] is False
    assert np.isclose(out[0]["cw_p_holm"], 0.08)


def test_obrien_fleming_and_eprocess_properties():
    assert np.isclose(obrien_fleming_spending(1.0, alpha=0.05), 0.05, atol=1e-12)
    vals = [obrien_fleming_spending(s, alpha=0.05) for s in [0.25, 0.5, 0.75, 1.0]]
    assert all(a < b for a, b in zip(vals, vals[1:]))

    # Under strong true signal, e-process grows well above 1/alpha = 20
    rng = np.random.default_rng(7)
    x = rng.normal(size=120)
    y = 0.01 + 0.08 * x + 0.05 * rng.normal(size=120)
    yhat = 0.01 + 0.08 * x
    ybar = np.full(120, 0.01)
    e_sig = cw_eprocess(clark_west_series(y, yhat, ybar))
    assert e_sig[-1] > 20.0

    # Under pure symmetric null across 200 paths, fraction ever crossing 20 is <= 0.06
    crossings = 0
    for seed in range(200):
        r = np.random.default_rng(1000 + seed)
        yn = r.normal(size=100)
        yp = 0.2 * r.normal(size=100)
        ep = cw_eprocess(clark_west_series(yn, yp, np.zeros(100)))
        if np.max(ep) >= 20.0:
            crossings += 1
    assert crossings / 200 <= 0.06


def test_backtest_wait_holds_previous_position_and_applies_costs():
    rets = np.array([0.10, 0.10, -0.10, 0.05])
    rf = np.array([0.01, 0.01, 0.01, 0.01])
    # Signals: BUY, WAIT (holds BUY), SELL (goes cash), WAIT (holds cash)
    sigs = np.array([2, 1, 0, 1])
    res0 = simulate_long_only(sigs, rets, rf, cost_bps=0.0, initial_position=0.0)
    expected_growth = (1.10) * (1.10) * (1.01) * (1.01)
    assert np.isclose(res0["total_return"], expected_growth - 1.0, atol=1e-12)
    assert res0["n_trades"] == 2
    assert np.isclose(res0["time_in_market"], 0.5)

    # With 50 bps one-way cost on 2 trades (entry at t=0, exit at t=2)
    res50 = simulate_long_only(sigs, rets, rf, cost_bps=50.0, initial_position=0.0)
    expected_net = (1.10 - 0.005) * (1.10) * (1.01 - 0.005) * (1.01)
    assert np.isclose(res50["total_return"], expected_net - 1.0, atol=1e-12)
    assert res50["total_return"] < res0["total_return"]


def test_v2_processed_panels_strict_chronology():
    for fname in ["panel_monthly_cvm.csv", "panel_monthly_long.csv", "panel_weekly.csv"]:
        path = V2_PROCESSED / fname
        if not path.exists():
            continue
        df = pd.read_csv(path, parse_dates=["decision_date", "label_available_at"])
        valid = df.dropna(subset=["decision_date", "label_available_at"])
        assert (valid["label_available_at"] > valid["decision_date"]).all(), f"Bad chronology in {fname}"

