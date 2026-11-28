"""Economic backtest engine comparing ML (gated & un-gated) against Buy-and-Hold, CDI,
fixed rules (Fundamentalist CVM & SMA-10m), and naive/random ("dumb") heuristics net of transaction costs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vale3repro.v2 import V2_CONFIG, V2_OUTPUT, V2_PROCESSED


def simulate_long_only(
    signals: np.ndarray,
    asset_returns: np.ndarray,
    rf_returns: np.ndarray,
    cost_bps: float = 25.0,
    initial_position: float = 0.0,
    cer_gamma: float = 3.0,
) -> dict:
    """Simulate a long-only decision bot where BUY=1, SELL=0 (CDI), WAIT=hold previous position.

    Args:
        signals: array of {0 (SELL), 1 (WAIT), 2 (BUY)}
        asset_returns: realized next-month asset return r_{t+1}
        rf_returns: realized next-month CDI return rf_{t+1}
        cost_bps: one-way transaction cost in basis points (e.g., 25 bps = 0.0025)
        initial_position: 0.0 (starts in cash/CDI) or 1.0 (starts invested)
    """
    tc = cost_bps / 10_000.0
    pos = float(initial_position)
    n = len(asset_returns)
    net_rets = np.zeros(n, dtype=float)
    turns = np.zeros(n, dtype=float)
    positions = np.zeros(n, dtype=float)

    for i in range(n):
        sig = int(signals[i])
        if sig == 2:
            target = 1.0
        elif sig == 0:
            target = 0.0
        else:
            target = pos
        turn = abs(target - pos)
        net_rets[i] = target * asset_returns[i] + (1.0 - target) * rf_returns[i] - turn * tc
        turns[i] = turn
        positions[i] = target
        pos = target

    cum_growth = float(np.prod(1.0 + net_rets))
    total_ret = cum_growth - 1.0
    ann_ret = float(cum_growth ** (12.0 / n) - 1.0) if cum_growth > 0 else -1.0
    ann_vol = float(np.std(net_rets, ddof=1) * np.sqrt(12.0)) if n > 1 else 0.0
    excess = net_rets - rf_returns
    ex_std = float(np.std(excess, ddof=1)) if n > 1 else 0.0
    sharpe = float(np.sqrt(12.0) * np.mean(excess) / ex_std) if ex_std > 1e-10 else 0.0
    downside = excess[excess < 0]
    down_std = float(np.sqrt(np.mean(downside**2))) if len(downside) > 0 else 0.0
    sortino = float(np.sqrt(12.0) * np.mean(excess) / down_std) if down_std > 1e-10 else 0.0

    # Max drawdown on wealth curve
    wealth = np.cumprod(1.0 + net_rets)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    max_dd = float(np.min(wealth / peak - 1.0))

    # Annualized Certainty Equivalent Return (Campbell & Thompson 2008): E[r] - 0.5 * gamma * Var(r)
    cer_ann = float(12.0 * (np.mean(net_rets) - 0.5 * cer_gamma * np.var(net_rets, ddof=1)))
    return {
        "n_months": n,
        "cost_bps": cost_bps,
        "total_return": total_ret,
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "cer_ann": cer_ann,
        "mean_monthly_turnover": float(np.mean(turns)),
        "time_in_market": float(np.mean(positions)),
        "n_trades": int(np.sum(turns > 0)),
    }


def _fixed_fundamentalist_signals(sub: pd.DataFrame) -> np.ndarray | None:
    """Transparent point-in-time CVM fundamentalist rule:
    Score in {0..3} counting positive operating_margin_ttm, cash_flow_to_assets_ttm, revenue_growth_yoy.
      - Score == 3 -> BUY (2)
      - Score <= 1 -> SELL (0)
      - Score == 2 -> WAIT (1)
    """
    cols = ["operating_margin_ttm", "cash_flow_to_assets_ttm", "revenue_growth_yoy"]
    if not all(c in sub.columns for c in cols) or sub[cols].isna().all().any():
        return None
    score = (
        (sub["operating_margin_ttm"].to_numpy(dtype=float) > 0).astype(int)
        + (sub["cash_flow_to_assets_ttm"].to_numpy(dtype=float) > 0).astype(int)
        + (sub["revenue_growth_yoy"].to_numpy(dtype=float) > 0).astype(int)
    )
    return np.where(score == 3, 2, np.where(score <= 1, 0, 1))


def _fixed_sma10_signals(sub: pd.DataFrame) -> np.ndarray:
    """Faber (2007) 10-month SMA trend rule: close > SMA(10) -> BUY (2), else SELL (0)."""
    above = sub["above_sma_10m"].to_numpy(dtype=float)
    return np.where(np.isnan(above), 1, np.where(above > 0.5, 2, 0))


def _naive_contrarian_signals(sub: pd.DataFrame) -> np.ndarray:
    """Naive contrarian ('caiu compra, subiu vende'): r_{t} < 0 -> BUY (2), r_{t} > 0 -> SELL (0)."""
    r1 = sub["asset_return_1m"].to_numpy(dtype=float)
    return np.where(np.isnan(r1), 1, np.where(r1 < 0, 2, 0))


def _naive_momentum1m_signals(sub: pd.DataFrame) -> np.ndarray:
    """Naive 1-month trend chaser ('subiu compra, caiu vende'): r_{t} > 0 -> BUY (2), r_{t} < 0 -> SELL (0)."""
    r1 = sub["asset_return_1m"].to_numpy(dtype=float)
    return np.where(np.isnan(r1), 1, np.where(r1 > 0, 2, 0))


def _random_monkey_benchmark(
    asset_returns: np.ndarray,
    rf_returns: np.ndarray,
    cost_bps: float,
    n_seeds: int = 1000,
    seed: int = 2027,
) -> dict:
    """Blindfolded monkey strategy: uniform random {SELL, WAIT, BUY} over 1,000 seeds."""
    rng = np.random.default_rng(seed)
    n = len(asset_returns)
    sharpes, anns, dds, cers, turns = [], [], [], [], []
    for _ in range(n_seeds):
        sigs = rng.integers(0, 3, size=n)
        res = simulate_long_only(sigs, asset_returns, rf_returns, cost_bps=cost_bps, initial_position=0.0)
        sharpes.append(res["sharpe"])
        anns.append(res["ann_return"])
        dds.append(res["max_drawdown"])
        cers.append(res["cer_ann"])
        turns.append(res["mean_monthly_turnover"])
    return {
        "n_months": n,
        "cost_bps": cost_bps,
        "total_return": float(np.median([(1.0 + a) ** (n / 12.0) - 1.0 for a in anns])),
        "ann_return": float(np.mean(anns)),
        "ann_return_p05": float(np.quantile(anns, 0.05)),
        "ann_return_p95": float(np.quantile(anns, 0.95)),
        "ann_vol": np.nan,
        "sharpe": float(np.mean(sharpes)),
        "sharpe_p05": float(np.quantile(sharpes, 0.05)),
        "sharpe_p95": float(np.quantile(sharpes, 0.95)),
        "sortino": np.nan,
        "max_drawdown": float(np.mean(dds)),
        "cer_ann": float(np.mean(cers)),
        "mean_monthly_turnover": float(np.mean(turns)),
        "time_in_market": 0.5,
        "n_trades": np.nan,
    }


def main() -> pd.DataFrame:
    panel = pd.read_csv(
        V2_PROCESSED / "panel_monthly_cvm.csv",
        parse_dates=["month", "decision_date", "label_available_at"],
    )
    preds = pd.read_csv(
        V2_OUTPUT / "monthly_cvm/predictions.csv",
        parse_dates=["month", "decision_date"],
    )
    metrics = pd.read_csv(V2_OUTPUT / "monthly_cvm/metrics.csv")
    cost_grid = V2_CONFIG["inference"]["transaction_costs_bps"]
    cer_gamma = V2_CONFIG["inference"]["cer_gamma"]

    rows = []
    for asset in preds["asset"].unique():
        # Evaluate on retrospective months (common evaluation window for this asset)
        p_asset = preds[(preds["asset"] == asset) & (preds["period"] == "retrospective")]
        # Align panel rows to exact evaluated retrospective decision dates
        eval_dates = np.sort(p_asset["decision_date"].unique())
        sub = (
            panel[(panel["asset"] == asset) & (panel["decision_date"].isin(eval_dates))]
            .sort_values("decision_date")
            .reset_index(drop=True)
        )
        r_asset = sub["next_month_return"].to_numpy(dtype=float)
        # Avoid currency mismatch: B3 assets earn Brazilian CDI in cash; US index DJI uses 0% USD cash
        if asset == "DJI":
            r_rf = np.zeros(len(sub), dtype=float)
        else:
            r_rf = np.nan_to_num(sub["next_month_cdi"].to_numpy(dtype=float), nan=0.0)
        sector = str(sub["sector"].iloc[0])
        cluster = str(sub["cluster"].iloc[0])

        # Select representative ML strategies:
        #   - P / Ridge (v1 primary anchor)
        #   - PM / Ensemble (best diversified modern ML/econometric ensemble)
        #   - Best retrospective model by R2_OS for this asset (to inspect even best-case un-gated ML!)
        m_retro = metrics[(metrics["asset"] == asset) & (metrics["period"] == "retrospective")]
        any_approved = bool(m_retro["gate_holm_approved"].any())
        best_row = m_retro.loc[m_retro["r2_os"].idxmax()]

        strategies: list[tuple[str, str, np.ndarray, float]] = [
            ("Buy_and_Hold", "benchmark", np.full(len(sub), 2, dtype=int), 1.0),
            ("Cash_CDI", "benchmark", np.full(len(sub), 0, dtype=int), 0.0),
            ("Fixed_SMA10m", "fixed_rule", _fixed_sma10_signals(sub), 0.0),
            ("Naive_Contrarian", "naive_heuristic", _naive_contrarian_signals(sub), 0.0),
            ("Naive_Momentum1m", "naive_heuristic", _naive_momentum1m_signals(sub), 0.0),
        ]
        fund_sig = _fixed_fundamentalist_signals(sub)
        if fund_sig is not None:
            strategies.append(("Fixed_Fundamentalist", "fixed_rule", fund_sig, 0.0))

        # Add un-gated ML strategies across mappings for P/Ridge, PM/Ensemble, and Ex-post Best (hindsight upper bound)
        ml_picks = [
            ("ML_PRidge", "P", "Ridge"),
            ("ML_PMEnsemble", "PM", "Ensemble"),
            ("ML_ExPostBest", str(best_row["block"]), str(best_row["model"])),
        ]
        for label, blk, mdl in ml_picks:
            g = p_asset[(p_asset["block"] == blk) & (p_asset["model"] == mdl)].sort_values("decision_date")
            if len(g) != len(sub):
                continue
            for col, tag in [
                ("pred_cls_marginal", "Marginal"),
                ("pred_cls_forecast_dist", "ForecastDist"),
                ("pred_cls_cost_zone", "CostZone"),
            ]:
                cat = "expost_bound" if label == "ML_ExPostBest" else "ungated_ml"
                strategies.append((f"{label}_{tag}", cat, g[col].to_numpy(dtype=int), 0.0))

        # Gated ML policies (when gate rejects -> fallback to Cash/CDI, Fixed SMA-10m, or Fixed Fundamentalist)
        if any_approved:
            app_row = m_retro[m_retro["gate_holm_approved"]].sort_values("r2_os", ascending=False).iloc[0]
            g_app = p_asset[(p_asset["block"] == app_row["block"]) & (p_asset["model"] == app_row["model"])].sort_values("decision_date")
            gated_sig_cdi = g_app["pred_cls_forecast_dist"].to_numpy(dtype=int)
            gated_sig_sma = g_app["pred_cls_forecast_dist"].to_numpy(dtype=int)
            gated_sig_fund = g_app["pred_cls_forecast_dist"].to_numpy(dtype=int)
        else:
            # Gate rejects -> WAIT from cash (= CDI) OR fallback to fixed rule
            gated_sig_cdi = np.full(len(sub), 1, dtype=int)
            gated_sig_sma = _fixed_sma10_signals(sub)
            gated_sig_fund = fund_sig if fund_sig is not None else np.full(len(sub), 2, dtype=int)
        strategies.append(("Gated_ML_FallbackCDI", "gated_ml", gated_sig_cdi, 0.0))
        strategies.append(("Gated_ML_FallbackSMA10", "gated_ml", gated_sig_sma, 0.0))
        strategies.append(("Gated_ML_FallbackFund", "gated_ml", gated_sig_fund, 0.0))

        for cost_bps in cost_grid:
            for sname, scat, sigs, init_pos in strategies:
                res = simulate_long_only(
                    sigs, r_asset, r_rf, cost_bps=cost_bps, initial_position=init_pos, cer_gamma=cer_gamma
                )
                rows.append(
                    {
                        "asset": asset,
                        "sector": sector,
                        "cluster": cluster,
                        "strategy": sname,
                        "category": scat,
                        "gate_approved_any": any_approved,
                        **res,
                    }
                )
            # Random monkey strategy (1,000 seeds)
            monkey = _random_monkey_benchmark(r_asset, r_rf, cost_bps=cost_bps, n_seeds=1000, seed=2027)
            rows.append(
                {
                    "asset": asset,
                    "sector": sector,
                    "cluster": cluster,
                    "strategy": "Naive_RandomMonkey",
                    "category": "naive_heuristic",
                    "gate_approved_any": any_approved,
                    **monkey,
                }
            )

    bt_df = pd.DataFrame(rows)
    out_dir = V2_OUTPUT / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    bt_df.to_csv(out_dir / "backtest_all_assets.csv", index=False)

    # Panel-level summary at 25 bps
    s25 = (
        bt_df[bt_df["cost_bps"] == 25]
        .groupby(["category", "strategy"], as_index=False)
        .agg(
            assets=("asset", "nunique"),
            median_ann_return=("ann_return", "median"),
            mean_ann_return=("ann_return", "mean"),
            median_sharpe=("sharpe", "median"),
            mean_sharpe=("sharpe", "mean"),
            median_max_dd=("max_drawdown", "median"),
            median_cer=("cer_ann", "median"),
            mean_turnover=("mean_monthly_turnover", "mean"),
        )
        .sort_values("median_sharpe", ascending=False)
    )
    s25.to_csv(out_dir / "backtest_summary_25bps.csv", index=False)
    print("\n=== PANEL BACKTEST SUMMARY AT 25 BPS ===")
    print(s25.to_string(index=False), flush=True)
    return bt_df


if __name__ == "__main__":
    main()
