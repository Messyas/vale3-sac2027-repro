"""Prespecified econometric and machine-learning models across multi-asset horizons."""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from arch import arch_model
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from vale3repro.v2 import V2_CONFIG, V2_OUTPUT, V2_PROCESSED
from vale3repro.v2.stats import (
    bh_adjust,
    evaluate_family_gate,
    score_forecasts,
)
from vale3repro.v2.volatility import bucket_from_band, ewma_volatility

FEATURE_BLOCKS_MONTHLY = {
    "P": ["peer_return_1m"],
    "PM": ["peer_return_1m", "asset_return_1m", "asset_return_3m", "asset_volatility_21d"],
    "PF": [
        "peer_return_1m",
        "operating_margin_ttm",
        "cash_flow_to_assets_ttm",
        "revenue_growth_yoy",
    ],
}

FEATURE_BLOCKS_WEEKLY = {
    "P": ["peer_return_1w"],
    "PM": ["peer_return_1w", "asset_return_1w", "asset_return_4w", "asset_volatility_21d"],
}


def _fit_predict_ridge_cv(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> float:
    """Expanding time-series CV for Ridge alpha strictly inside training window."""
    scaler = StandardScaler()
    Zs = scaler.fit_transform(X_tr)
    Zt = scaler.transform(X_te)
    alphas = (0.1, 1.0, 10.0, 50.0, 200.0)
    n = len(y_tr)
    # 3-fold expanding inner validation over the last 30% of training window
    val_start = max(24, int(0.7 * n))
    splits = np.array_split(np.arange(val_start, n), 3)
    best_alpha, best_mse = 10.0, np.inf
    for alpha in alphas:
        errs = []
        for val_idx in splits:
            if len(val_idx) == 0:
                continue
            tr_end = int(val_idx[0])
            sc_i = StandardScaler()
            Zi = sc_i.fit_transform(X_tr[:tr_end])
            Zv = sc_i.transform(X_tr[val_idx])
            m = Ridge(alpha=alpha)
            m.fit(Zi, y_tr[:tr_end])
            errs.append(np.mean((y_tr[val_idx] - m.predict(Zv)) ** 2))
        mse = float(np.mean(errs)) if errs else np.inf
        if mse < best_mse:
            best_mse, best_alpha = mse, alpha
    model = Ridge(alpha=best_alpha)
    model.fit(Zs, y_tr)
    return float(model.predict(Zt)[0])


def _fit_predict_enet_cv(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> float:
    """Expanding time-series CV for ElasticNet strictly inside training window."""
    scaler = StandardScaler()
    Zs = scaler.fit_transform(X_tr)
    Zt = scaler.transform(X_te)
    n = len(y_tr)
    val_start = max(24, int(0.7 * n))
    splits = np.array_split(np.arange(val_start, n), 3)
    grid = [(0.005, 0.5), (0.02, 0.5), (0.05, 0.5), (0.02, 0.2), (0.05, 0.8)]
    best_cfg, best_mse = (0.02, 0.5), np.inf
    for alpha, l1_ratio in grid:
        errs = []
        for val_idx in splits:
            if len(val_idx) == 0:
                continue
            tr_end = int(val_idx[0])
            sc_i = StandardScaler()
            Zi = sc_i.fit_transform(X_tr[:tr_end])
            Zv = sc_i.transform(X_tr[val_idx])
            m = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=1500)
            m.fit(Zi, y_tr[:tr_end])
            errs.append(np.mean((y_tr[val_idx] - m.predict(Zv)) ** 2))
        mse = float(np.mean(errs)) if errs else np.inf
        if mse < best_mse:
            best_mse, best_cfg = mse, (alpha, l1_ratio)
    model = ElasticNet(alpha=best_cfg[0], l1_ratio=best_cfg[1], max_iter=1500)
    model.fit(Zs, y_tr)
    return float(model.predict(Zt)[0])


def _fit_predict_arimax_pair(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
) -> tuple[float, float]:
    """Fit stationary ARIMAX (p,0,q) by BIC and seasonal SARIMAX(1,0,0)x(1,0,0,12) in one pass.

    Returns (arimax_pred, sarimax_pred). Avoids refitting shared base orders twice.
    """
    scaler = StandardScaler()
    Zs = scaler.fit_transform(X_tr)
    Zt = scaler.transform(X_te)
    y_pct = y_tr * 100.0
    fallback = float(y_tr.mean())
    base_candidates = [((0, 0, 0), (0, 0, 0, 0)), ((1, 0, 0), (0, 0, 0, 0))]
    best_base_bic, best_base_pred = np.inf, fallback
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order, sorder in base_candidates:
            try:
                mod = SARIMAX(
                    endog=y_pct,
                    exog=Zs,
                    order=order,
                    seasonal_order=sorder,
                    trend="c",
                    enforce_stationarity=True,
                    enforce_invertibility=True,
                )
                res = mod.fit(disp=False, maxiter=30, method="lbfgs")
                if np.isfinite(res.bic) and res.bic < best_base_bic:
                    fc = float(res.forecast(steps=1, exog=Zt)[0]) / 100.0
                    if np.isfinite(fc) and abs(fc) < 1.0:
                        best_base_bic, best_base_pred = float(res.bic), fc
            except Exception:
                continue

        # Seasonal SARIMAX: explicit seasonal AR(1)_12 component to test whether annual seasonality helps
        sarimax_pred = best_base_pred
        if len(y_tr) >= 60:
            try:
                smod = SARIMAX(
                    endog=y_pct,
                    exog=Zs,
                    order=(1, 0, 0),
                    seasonal_order=(1, 0, 0, 12),
                    trend="c",
                    enforce_stationarity=True,
                    enforce_invertibility=True,
                )
                sres = smod.fit(disp=False, maxiter=30, method="lbfgs")
                sfc = float(sres.forecast(steps=1, exog=Zt)[0]) / 100.0
                if np.isfinite(sfc) and abs(sfc) < 1.0:
                    sarimax_pred = sfc
            except Exception:
                pass
    return best_base_pred, sarimax_pred


def _fit_predict_garch_arx(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray
) -> tuple[float, float]:
    """ARX(1)-GARCH(1,1) returning (mean_forecast, conditional_volatility_forecast)."""
    scaler = StandardScaler()
    Zs = scaler.fit_transform(X_tr)
    Zt = scaler.transform(X_te)
    y_pct = y_tr * 100.0
    fallback_mean = float(y_tr.mean())
    fallback_vol = ewma_volatility(y_tr, lam=0.94)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            am = arch_model(y_pct, x=Zs, mean="ARX", lags=1, vol="GARCH", p=1, q=1, dist="normal")
            res = am.fit(disp="off", show_warning=False, options={"maxiter": 60})
            x_fc = {f"x{i}": np.array([Zt[0, i]]) for i in range(Zt.shape[1])}
            fc = res.forecast(horizon=1, x=x_fc, reindex=False)
            mu = float(fc.mean.iloc[-1, 0]) / 100.0
            vol = float(np.sqrt(max(fc.variance.iloc[-1, 0], 1e-8))) / 100.0
            if np.isfinite(mu) and np.isfinite(vol) and abs(mu) < 1.0 and 0.005 < vol < 0.8:
                return mu, vol
        except Exception:
            pass
    # Clean fallback: ARX(1) OLS mean + EWMA conditional volatility
    try:
        X_ar = np.column_stack([y_tr[:-1], Zs[1:]])
        m = Ridge(alpha=5.0).fit(X_ar, y_tr[1:])
        mu = float(m.predict(np.column_stack([[y_tr[-1]], Zt]))[0])
        if np.isfinite(mu) and abs(mu) < 1.0:
            return mu, fallback_vol
    except Exception:
        pass
    return fallback_mean, fallback_vol


def fit_predict_model(
    model_name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray
) -> float:
    if model_name == "Ridge":
        sc = StandardScaler()
        m = Ridge(alpha=1.0).fit(sc.fit_transform(X_tr), y_tr)
        return float(m.predict(sc.transform(X_te))[0])
    if model_name == "RidgeCV":
        return _fit_predict_ridge_cv(X_tr, y_tr, X_te)
    if model_name == "ElasticNet":
        return _fit_predict_enet_cv(X_tr, y_tr, X_te)
    if model_name == "ARIMAX":
        return _fit_predict_arimax_pair(X_tr, y_tr, X_te)[0]
    if model_name == "SARIMAX":
        return _fit_predict_arimax_pair(X_tr, y_tr, X_te)[1]
    if model_name == "GARCH_ARX":
        mu, _ = _fit_predict_garch_arx(X_tr, y_tr, X_te)
        return mu
    if model_name == "RandomForest":
        m = RandomForestRegressor(
            n_estimators=150,
            max_depth=3,
            min_samples_leaf=8,
            random_state=0,
            n_jobs=1,
        )
        m.fit(X_tr, y_tr)
        return float(m.predict(X_te)[0])
    if model_name == "GradBoost":
        m = GradientBoostingRegressor(
            n_estimators=50,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=8,
            subsample=0.8,
            random_state=0,
        )
        m.fit(X_tr, y_tr)
        return float(m.predict(X_te)[0])
    raise ValueError(f"Unknown model: {model_name}")


def add_decision_mappings(pred_df: pd.DataFrame, cutoff: float = 0.6745) -> pd.DataFrame:
    """Attach strictly point-in-time 3-class mappings to each (asset, block, model) forecast series.

    Mappings compared:
      1. pred_cls_marginal:     ybar_t +/- 0.6745 * sd_y_t (v1 baseline — suppresses signals)
      2. pred_cls_forecast_dist: past OOS forecast deviations quantiles (25%/75%) strictly <= t-1
      3. pred_cls_cond_prob:    conditional probability P(y > ybar_t | X_t) using cond_vol_t (> 0.55 / < 0.45)
      4. pred_cls_cost_zone:    cost-aware economic dead-zone: yhat_t - cdi_t > +0.0050 (BUY), < -0.0050 (SELL)
    """
    from scipy.stats import norm

    out = pred_df.copy()
    out["pred_cls_marginal"] = 1
    out["pred_cls_forecast_dist"] = 1
    out["pred_cls_cond_prob"] = 1
    out["pred_cls_cost_zone"] = 1

    for (asset, block, model), idx in out.groupby(["asset", "block", "model"], sort=False).groups.items():
        g = out.loc[idx].sort_values("decision_date")
        ordered_idx = g.index.to_numpy()
        preds = g["predicted"].to_numpy(dtype=float)
        base = g["baseline"].to_numpy(dtype=float)
        tr_sd = g["train_sd"].to_numpy(dtype=float)
        cond_vol = g["cond_vol"].to_numpy(dtype=float)
        cdi = g["risk_free"].to_numpy(dtype=float)

        m_cls = np.ones(len(g), dtype=int)
        f_cls = np.ones(len(g), dtype=int)
        c_cls = np.ones(len(g), dtype=int)
        e_cls = np.ones(len(g), dtype=int)

        devs = preds - base
        for i in range(len(g)):
            # 1. Marginal return threshold (v1)
            m_cls[i] = bucket_from_band(preds[i], base[i], cutoff * tr_sd[i])

            # 2. Forecast-distribution threshold (expanding empirical 25%/75% on past deviations)
            if i >= 12:
                q25, q75 = np.quantile(devs[:i], [0.25, 0.75])
                if q75 > q25:
                    if devs[i] < q25:
                        f_cls[i] = 0
                    elif devs[i] > q75:
                        f_cls[i] = 2
                    else:
                        f_cls[i] = 1
            elif i >= 4:
                s_dev = float(np.std(devs[:i], ddof=1))
                if s_dev > 1e-8:
                    f_cls[i] = bucket_from_band(devs[i], float(np.mean(devs[:i])), cutoff * s_dev)

            # 3. Conditional directional probability P(y_t > baseline_t | X_t)
            vol_i = cond_vol[i] if np.isfinite(cond_vol[i]) and cond_vol[i] > 1e-6 else tr_sd[i]
            p_up = float(norm.cdf((preds[i] - base[i]) / vol_i))
            if p_up >= 0.55:
                c_cls[i] = 2
            elif p_up <= 0.45:
                c_cls[i] = 0
            else:
                c_cls[i] = 1

            # 4. Cost-aware economic dead-zone (2x 25 bps round-trip hurdle = 50 bps over risk-free)
            rf_i = cdi[i] if np.isfinite(cdi[i]) else 0.0
            excess_pred = preds[i] - rf_i
            if excess_pred > 0.0050:
                e_cls[i] = 2
            elif excess_pred < -0.0050:
                e_cls[i] = 0
            else:
                e_cls[i] = 1

        out.loc[ordered_idx, "pred_cls_marginal"] = m_cls
        out.loc[ordered_idx, "pred_cls_forecast_dist"] = f_cls
        out.loc[ordered_idx, "pred_cls_cond_prob"] = c_cls
        out.loc[ordered_idx, "pred_cls_cost_zone"] = e_cls
    return out


def _run_monthly_cvm_asset(asset_cfg: dict, sub: pd.DataFrame, min_train: int, cutoff: float) -> list[dict]:
    aid = asset_cfg["id"]
    sub = sub.sort_values("decision_date").copy()
    has_fund = bool(asset_cfg.get("cvm_codes"))
    blocks_to_run = ["P", "PM", "PF"] if has_fund else ["P", "PM"]
    ensemble_members = ["RidgeCV", "ElasticNet", "ARIMAX", "RandomForest", "GradBoost"]

    common_req = (
        FEATURE_BLOCKS_MONTHLY["PF"] + FEATURE_BLOCKS_MONTHLY["PM"]
        if has_fund
        else FEATURE_BLOCKS_MONTHLY["PM"]
    )
    common_req = list(dict.fromkeys(common_req + ["next_month_return", "label_available_at", "decision_date"]))
    elig = sub.dropna(subset=common_req).sort_values("decision_date").reset_index(drop=True)
    if len(elig) <= min_train + 5:
        print(f"SKIP {aid}: only {len(elig)} eligible rows", flush=True)
        return []

    asset_records = []
    for row in elig.itertuples():
        train = elig[(elig.decision_date < row.decision_date) & (elig.label_available_at <= row.decision_date)]
        if len(train) < min_train:
            continue
        y_tr = train["next_month_return"].to_numpy(dtype=float)
        mean_y = float(y_tr.mean())
        sd_y = float(y_tr.std(ddof=1))
        ewma_sd = ewma_volatility(y_tr, lam=0.94)
        actual = float(row.next_month_return)
        act_cls = bucket_from_band(actual, mean_y, cutoff * sd_y)
        period = "retrospective" if row.month.year <= 2025 else "2026_check"
        rf = float(row.next_month_cdi) if np.isfinite(row.next_month_cdi) else 0.0

        for block in blocks_to_run:
            feats = FEATURE_BLOCKS_MONTHLY[block]
            X_tr = train[feats].to_numpy(dtype=float)
            X_te = np.array([[getattr(row, f) for f in feats]], dtype=float)
            arimax_p, sarimax_p = _fit_predict_arimax_pair(X_tr, y_tr, X_te)
            garch_p, garch_vol = _fit_predict_garch_arx(X_tr, y_tr, X_te)
            block_preds = {
                "Ridge": fit_predict_model("Ridge", X_tr, y_tr, X_te),
                "RidgeCV": fit_predict_model("RidgeCV", X_tr, y_tr, X_te),
                "ElasticNet": fit_predict_model("ElasticNet", X_tr, y_tr, X_te),
                "ARIMAX": arimax_p,
                "SARIMAX": sarimax_p,
                "GARCH_ARX": garch_p,
                "RandomForest": fit_predict_model("RandomForest", X_tr, y_tr, X_te),
                "GradBoost": fit_predict_model("GradBoost", X_tr, y_tr, X_te),
            }
            block_preds["Ensemble"] = float(np.mean([block_preds[k] for k in ensemble_members]))

            for mname, pred_val in block_preds.items():
                asset_records.append(
                    {
                        "asset": aid,
                        "sector": asset_cfg["sector"],
                        "cluster": asset_cfg["cluster"],
                        "month": row.month,
                        "decision_date": row.decision_date,
                        "period": period,
                        "block": block,
                        "model": mname,
                        "actual": actual,
                        "predicted": pred_val,
                        "baseline": mean_y,
                        "train_sd": sd_y,
                        "cond_vol": garch_vol if np.isfinite(garch_vol) else ewma_sd,
                        "risk_free": rf,
                        "actual_class": act_cls,
                        "train_n": len(train),
                        "train_label_max": train.label_available_at.max(),
                    }
                )
    print(f"Monthly CVM panel OK: {aid:6s} ({len(elig)} eligible, {len(asset_records)} forecast rows)", flush=True)
    return asset_records


def evaluate_panel_monthly_cvm() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all prespecified econometric + ML models across the 15-asset 2012-2026 monthly panel."""
    df = pd.read_csv(
        V2_PROCESSED / "panel_monthly_cvm.csv",
        parse_dates=["month", "decision_date", "label_available_at"],
    )
    hcfg = V2_CONFIG["horizons"]["monthly_cvm"]
    min_train = hcfg["min_train"]
    cutoff = V2_CONFIG["inference"]["cutoff"]
    lag = V2_CONFIG["inference"]["nw_lags_monthly"]

    nested = Parallel(n_jobs=6)(
        delayed(_run_monthly_cvm_asset)(
            asset_cfg, df[df["asset"] == asset_cfg["id"]].copy(), min_train, cutoff
        )
        for asset_cfg in V2_CONFIG["assets"]
    )
    all_preds = [rec for chunk in nested for rec in chunk]

    pred_df = pd.DataFrame(all_preds)
    # Strict anti-leakage assertion across the entire panel
    assert (pred_df["train_label_max"] <= pred_df["decision_date"]).all(), "LEAKAGE DETECTED!"
    pred_df = add_decision_mappings(pred_df, cutoff=cutoff)

    # Score every (asset, period, block, model) and apply per-asset Holm & cross-panel BH FDR
    metric_rows = []
    for (asset, sector, cluster, period, block, model), g in pred_df.groupby(
        ["asset", "sector", "cluster", "period", "block", "model"], sort=True
    ):
        g = g.sort_values("decision_date")
        n_boot = 2000 if period == "retrospective" else 0
        sc = score_forecasts(
            g["actual"].to_numpy(),
            g["predicted"].to_numpy(),
            g["baseline"].to_numpy(),
            g["actual_class"].to_numpy(),
            g["pred_cls_marginal"].to_numpy(),
            lag=lag,
            n_boot=n_boot,
            block_len=6,
            seed=2027,
        )
        # Also record Macro-F1 & sideways counts for alternative decision mappings
        from sklearn.metrics import f1_score

        ac = g["actual_class"].to_numpy(dtype=int)
        for col, tag in [
            ("pred_cls_forecast_dist", "fdist"),
            ("pred_cls_cond_prob", "cprob"),
            ("pred_cls_cost_zone", "czone"),
        ]:
            pc = g[col].to_numpy(dtype=int)
            sc[f"macro_f1_{tag}"] = float(f1_score(ac, pc, labels=[0, 1, 2], average="macro"))
            sc[f"sideways_{tag}"] = int((pc == 1).sum())
            sc[f"directional_rate_{tag}"] = float(np.mean(pc != 1))
        sc["directional_rate_marginal"] = float(np.mean(g["pred_cls_marginal"].to_numpy() != 1))
        metric_rows.append(
            {
                "asset": asset,
                "sector": sector,
                "cluster": cluster,
                "period": period,
                "block": block,
                "model": model,
                **sc,
            }
        )

    metrics_df = pd.DataFrame(metric_rows)
    # Apply unified Holm gate per asset across its retrospective candidate family
    retro_mask = metrics_df["period"] == "retrospective"
    metrics_df["cw_p_holm"] = np.nan
    metrics_df["cw_p_bh_panel"] = np.nan
    metrics_df["gate_single_approved"] = False
    metrics_df["gate_holm_approved"] = False
    metrics_df["gate_eprocess_approved"] = False

    for asset, idx in metrics_df[retro_mask].groupby("asset").groups.items():
        sub_rows = metrics_df.loc[idx].to_dict(orient="records")
        gated = evaluate_family_gate(sub_rows, alpha=V2_CONFIG["inference"]["alpha"])
        for row_idx, rec in zip(idx, gated):
            metrics_df.loc[row_idx, "cw_p_holm"] = rec["cw_p_holm"]
            metrics_df.loc[row_idx, "gate_single_approved"] = rec["gate_single_approved"]
            metrics_df.loc[row_idx, "gate_holm_approved"] = rec["gate_holm_approved"]
            metrics_df.loc[row_idx, "gate_eprocess_approved"] = rec["gate_eprocess_approved"]

    # Cross-panel Benjamini-Hochberg FDR across all retrospective (asset, block, model) tests
    metrics_df.loc[retro_mask, "cw_p_bh_panel"] = bh_adjust(
        metrics_df.loc[retro_mask, "cw_p_one_sided"].tolist()
    )

    out_dir = V2_OUTPUT / "monthly_cvm"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    metrics_df.to_csv(out_dir / "metrics.csv", index=False)
    return pred_df, metrics_df


def evaluate_extended_horizons() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate extended 2005-2026 monthly (T~180) and 2012-2026 weekly (T~500+) horizons."""
    fast_models = ["Ridge", "RidgeCV", "ElasticNet", "RandomForest", "GradBoost"]
    cutoff = V2_CONFIG["inference"]["cutoff"]

    results = {}
    for hz_name, fname, date_col, target_col, blocks, min_train, lag, cut_str in [
        (
            "monthly_long",
            "panel_monthly_long.csv",
            "month",
            "next_month_return",
            {"P": ["peer_return_1m"], "PM": ["peer_return_1m", "asset_return_1m", "asset_return_3m", "asset_volatility_21d"]},
            V2_CONFIG["horizons"]["monthly_long"]["min_train"],
            V2_CONFIG["inference"]["nw_lags_monthly"],
            "2025-12-31",
        ),
        (
            "weekly",
            "panel_weekly.csv",
            "week",
            "next_week_return",
            FEATURE_BLOCKS_WEEKLY,
            V2_CONFIG["horizons"]["weekly"]["min_train"],
            V2_CONFIG["inference"]["nw_lags_weekly"],
            "2025-12-31",
        ),
    ]:
        df = pd.read_csv(
            V2_PROCESSED / fname,
            parse_dates=[date_col, "decision_date", "label_available_at"],
        )

        def _run_ext_asset(aid: str, sub: pd.DataFrame) -> list[dict]:
            req = list(dict.fromkeys(blocks["PM"] + [target_col, "decision_date", "label_available_at"]))
            elig = sub.dropna(subset=req).sort_values("decision_date").reset_index(drop=True)
            if len(elig) <= min_train + 20:
                return []
            d_dates = elig["decision_date"].to_numpy()
            l_dates = elig["label_available_at"].to_numpy()
            y_all = elig[target_col].to_numpy(dtype=float)
            p_dates = elig[date_col].to_numpy()
            sector = str(elig["sector"].iloc[0])
            cluster = str(elig["cluster"].iloc[0])
            X_mats = {b: elig[cols].to_numpy(dtype=float) for b, cols in blocks.items()}
            step_refit = 4 if hz_name == "weekly" else 1
            cached_models = {}
            out_rows = []
            for i in range(min_train, len(elig)):
                tr_mask = (d_dates[:i] < d_dates[i]) & (l_dates[:i] <= d_dates[i])
                tr_idx = np.where(tr_mask)[0]
                if len(tr_idx) < min_train:
                    continue
                y_tr = y_all[tr_idx]
                mean_y = float(y_tr.mean())
                sd_y = float(y_tr.std(ddof=1))
                actual = float(y_all[i])
                period = "retrospective" if pd.Timestamp(p_dates[i]) <= pd.Timestamp(cut_str) else "2026_check"
                act_cls = bucket_from_band(actual, mean_y, cutoff * sd_y)
                for b in blocks:
                    X_tr = X_mats[b][tr_idx]
                    X_te = X_mats[b][i : i + 1]
                    b_preds = {}
                    for mname in fast_models:
                        key = (b, mname)
                        if mname in ("RandomForest", "GradBoost") and step_refit > 1:
                            if key not in cached_models or (i - min_train) % step_refit == 0:
                                if mname == "RandomForest":
                                    mdl = RandomForestRegressor(
                                        n_estimators=100, max_depth=3, min_samples_leaf=10, random_state=0, n_jobs=1
                                    ).fit(X_tr, y_tr)
                                else:
                                    mdl = GradientBoostingRegressor(
                                        n_estimators=50, learning_rate=0.05, max_depth=2, min_samples_leaf=10, subsample=0.8, random_state=0
                                    ).fit(X_tr, y_tr)
                                cached_models[key] = mdl
                            b_preds[mname] = float(cached_models[key].predict(X_te)[0])
                        else:
                            b_preds[mname] = fit_predict_model(mname, X_tr, y_tr, X_te)
                    b_preds["Ensemble"] = float(np.mean([b_preds[k] for k in fast_models]))
                    for mname, pv in b_preds.items():
                        out_rows.append(
                            {
                                "asset": aid,
                                "sector": sector,
                                "cluster": cluster,
                                "decision_date": d_dates[i],
                                "period": period,
                                "block": b,
                                "model": mname,
                                "actual": actual,
                                "predicted": pv,
                                "baseline": mean_y,
                                "actual_class": act_cls,
                                "predicted_class": bucket_from_band(pv, mean_y, cutoff * sd_y),
                                "train_n": len(tr_idx),
                            }
                        )
            print(f"Extended {hz_name:12s} OK: {aid:6s}", flush=True)
            return out_rows

        nested_ext = Parallel(n_jobs=6)(
            delayed(_run_ext_asset)(aid, sub.copy()) for aid, sub in df.groupby("asset", sort=False)
        )
        preds_all = [r for chunk in nested_ext for r in chunk]

        p_df = pd.DataFrame(preds_all)
        m_rows = []
        for (asset, sector, cluster, period, block, model), g in p_df.groupby(
            ["asset", "sector", "cluster", "period", "block", "model"], sort=True
        ):
            g = g.sort_values("decision_date")
            sc = score_forecasts(
                g["actual"].to_numpy(),
                g["predicted"].to_numpy(),
                g["baseline"].to_numpy(),
                g["actual_class"].to_numpy(),
                g["predicted_class"].to_numpy(),
                lag=lag,
                n_boot=0,
            )
            m_rows.append(
                {
                    "horizon": hz_name,
                    "asset": asset,
                    "sector": sector,
                    "cluster": cluster,
                    "period": period,
                    "block": block,
                    "model": model,
                    **sc,
                }
            )
        m_df = pd.DataFrame(m_rows)
        retro = m_df["period"] == "retrospective"
        m_df["cw_p_holm"] = np.nan
        m_df["gate_single_approved"] = False
        m_df["gate_holm_approved"] = False
        m_df["gate_eprocess_approved"] = False
        for asset, idx in m_df[retro].groupby("asset").groups.items():
            gated = evaluate_family_gate(m_df.loc[idx].to_dict(orient="records"), alpha=0.05)
            for r_idx, rec in zip(idx, gated):
                m_df.loc[r_idx, "cw_p_holm"] = rec["cw_p_holm"]
                m_df.loc[r_idx, "gate_single_approved"] = rec["gate_single_approved"]
                m_df.loc[r_idx, "gate_holm_approved"] = rec["gate_holm_approved"]
                m_df.loc[r_idx, "gate_eprocess_approved"] = rec["gate_eprocess_approved"]
        m_df.loc[retro, "cw_p_bh_panel"] = bh_adjust(m_df.loc[retro, "cw_p_one_sided"].tolist())
        out_dir = V2_OUTPUT / hz_name
        out_dir.mkdir(parents=True, exist_ok=True)
        p_df.to_csv(out_dir / "predictions.csv", index=False)
        m_df.to_csv(out_dir / "metrics.csv", index=False)
        results[hz_name] = m_df

    return results["monthly_long"], results["weekly"]


def main():
    evaluate_panel_monthly_cvm()
    evaluate_extended_horizons()


if __name__ == "__main__":
    main()

