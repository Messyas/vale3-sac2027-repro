"""Monte Carlo simulation suite for v2:
  1. Clark-West & Gate finite-sample size across ALL model families (linear, penalized, non-linear, time-series).
  2. Horizon-power curves quantifying low power at T=82 vs T=180..800.
  3. Three-class decision mapping under genuine signal (marginal vs forecast-dist vs conditional-prob vs cost-zone).
  4. Repeated promotion testing under overlapping expanding windows + sequential gate controls (OBF & e-process).
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ks_2samp, norm
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from vale3repro import config as v1_config
from vale3repro.v2 import V2_OUTPUT
from vale3repro.v2.stats import (
    clark_west_series,
    cw_eprocess,
    giacomini_white_unconditional,
    holm_adjust,
    newey_west_one_sided,
    obrien_fleming_spending,
    r2_os,
)
from vale3repro.v2.volatility import bucket_from_band


def wilson_ci(successes: int, count: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = successes / count
    denom = 1.0 + z * z / count
    center = (p + z * z / (2.0 * count)) / denom
    radius = z * np.sqrt(p * (1.0 - p) / count + z * z / (4.0 * count * count)) / denom
    return float(center - radius), float(center + radius)


def _load_vale_geometry():
    """Exact VALE3 complete-case retrospective geometry (162 rows -> 82 eval months)."""
    df = pd.read_csv(
        v1_config.DATASET,
        parse_dates=["month", "decision_date", "label_available_at"],
    )
    req = [
        "peer_miner_return_1m",
        "operating_margin_ttm",
        "cash_flow_to_assets_ttm",
        "revenue_growth_yoy",
        "next_month_return",
        "label_available_at",
        "decision_date",
    ]
    elig = df.dropna(subset=req).sort_values("decision_date").reset_index(drop=True)
    cut = elig[elig["month"].dt.to_period("M") <= pd.Period("2025-12", freq="M")]
    windows = []
    for row in cut.itertuples():
        tr = cut[(cut.decision_date < row.decision_date) & (cut.label_available_at <= row.decision_date)]
        if len(tr) >= 72:
            tr_idx = elig.index[elig.month.isin(tr.month)].to_numpy()
            te_idx = int(elig.index[elig.month == row.month][0])
            windows.append((te_idx, tr_idx))
    X_p = elig[["peer_miner_return_1m"]].to_numpy(dtype=float)
    X_pf = elig[
        ["peer_miner_return_1m", "operating_margin_ttm", "cash_flow_to_assets_ttm", "revenue_growth_yoy"]
    ].to_numpy(dtype=float)
    y = elig["next_month_return"].to_numpy(dtype=float)
    return X_p, X_pf, y, windows


def _circular_block_noise(zy: np.ndarray, rng: np.random.Generator, block_len: int = 6) -> np.ndarray:
    n = len(zy)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=n_blocks)
    idx = ((starts[:, None] + np.arange(block_len)) % n).reshape(-1)[:n]
    noise = zy[idx].copy()
    # Random sign flip per block preserves heteroskedastic clustering while zeroing mean & autocorrelation
    signs = rng.choice([-1.0, 1.0], size=n_blocks)
    sign_vec = np.repeat(signs, block_len)[:n]
    return noise * sign_vec


def _closed_form_ridge_series(X_1d: np.ndarray, y: np.ndarray, windows, alpha: float = 1.0):
    actual, pred, base = [], [], []
    for te_idx, tr_idx in windows:
        xt = X_1d[tr_idx]
        yt = y[tr_idx]
        xm, xs = xt.mean(), xt.std(ddof=0)
        xs = xs if xs > 0 else 1.0
        z = (xt - xm) / xs
        zt = (X_1d[te_idx] - xm) / xs
        ym = yt.mean()
        coef = float((z @ (yt - ym)) / (z @ z + alpha))
        actual.append(y[te_idx])
        pred.append(ym + coef * zt)
        base.append(ym)
    return np.asarray(actual), np.asarray(pred), np.asarray(base)


def _make_model(name: str):
    if name == "OLS":
        return LinearRegression()
    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "ElasticNet":
        return make_pipeline(StandardScaler(), ElasticNet(alpha=0.02, l1_ratio=0.5, max_iter=1000))
    if name == "ARX1":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=30, max_depth=4, min_samples_leaf=5, random_state=0, n_jobs=1)
    if name == "GradBoost":
        return GradientBoostingRegressor(n_estimators=40, learning_rate=0.05, max_depth=2, min_samples_leaf=8, subsample=0.8, random_state=0)
    if name == "kNN":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(5))
    if name == "Tree":
        return DecisionTreeRegressor(random_state=0)
    if name == "SVR":
        return make_pipeline(StandardScaler(), SVR())
    if name == "MLP":
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), max_iter=120, random_state=0))
    raise ValueError(name)


def _eval_one_size_rep(rep: int, model_name: str, block: str, dgp: str, X_mat: np.ndarray, y_real: np.ndarray, windows) -> tuple[float, float, float, float]:
    """Run one H0 replication for a given model family and return (r2, cw_p, gw_p, e_max)."""
    rng = np.random.default_rng(np.random.SeedSequence([202701, hash((model_name, block, dgp)) & 0xFFFF, rep]))
    mu_y, sd_y = float(y_real.mean()), float(y_real.std(ddof=1))
    zy = (y_real - mu_y) / sd_y
    if dgp == "iid":
        noise = rng.permutation(zy)
    else:
        noise = _circular_block_noise(zy, rng, block_len=6)
    y_syn = mu_y + sd_y * noise

    actual, pred, base = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for te_idx, tr_idx in windows:
            yt = y_syn[tr_idx]
            ym = float(yt.mean())
            if model_name == "ARX1":
                # Lagged target + exogenous features
                X_tr = np.column_stack([y_syn[tr_idx[:-1]], X_mat[tr_idx[1:]]])
                y_fit = y_syn[tr_idx[1:]]
                X_te = np.column_stack([[y_syn[tr_idx[-1]]], X_mat[te_idx : te_idx + 1]])
            else:
                X_tr = X_mat[tr_idx]
                y_fit = yt
                X_te = X_mat[te_idx : te_idx + 1]
            mdl = _make_model(model_name)
            mdl.fit(X_tr, y_fit)
            actual.append(y_syn[te_idx])
            pred.append(float(mdl.predict(X_te)[0]))
            base.append(ym)

    a = np.asarray(actual)
    p = np.asarray(pred)
    b = np.asarray(base)
    r2 = r2_os(a, p, b)
    cw_f = clark_west_series(a, p, b)
    _, cw_p = newey_west_one_sided(cw_f, lag=3, dist="t")
    _, gw_p = giacomini_white_unconditional(a, p, b, lag=3)
    e_max = float(np.max(cw_eprocess(cw_f)))
    return r2, cw_p, gw_p, e_max


def run_cw_size_audit(n_reps_fast: int = 1000, n_reps_slow: int = 200) -> pd.DataFrame:
    """Study A: Finite-sample Type I error (size under H0) of Clark-West, Joint Gate, and GW across all models."""
    X_p, X_pf, y, windows = _load_vale_geometry()
    specs = [
        ("OLS", "P", "iid", n_reps_fast),
        ("Ridge", "P", "iid", n_reps_fast),
        ("Ridge", "PF", "iid", n_reps_fast),
        ("Ridge", "P", "block_het", n_reps_fast),
        ("ElasticNet", "PF", "iid", n_reps_slow),
        ("ARX1", "P", "iid", n_reps_fast),
        ("RandomForest", "P", "iid", n_reps_slow),
        ("RandomForest", "PF", "iid", n_reps_slow),
        ("RandomForest", "PF", "block_het", n_reps_slow),
        ("GradBoost", "PF", "iid", n_reps_slow),
        ("kNN", "PF", "iid", n_reps_slow),
        ("Tree", "PF", "iid", n_reps_slow),
        ("SVR", "PF", "iid", n_reps_slow),
        ("MLP", "PF", "iid", n_reps_slow),
    ]
    rows = []
    for model_name, block, dgp, n_reps in specs:
        X_mat = X_p if block == "P" else X_pf
        res = Parallel(n_jobs=6)(
            delayed(_eval_one_size_rep)(rep, model_name, block, dgp, X_mat, y, windows)
            for rep in range(1, n_reps + 1)
        )
        arr = np.asarray(res, dtype=float)
        r2s, cw_ps, gw_ps, e_maxs = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        cw_rej = int(np.sum(cw_ps < 0.05))
        gate_rej = int(np.sum((r2s > 0) & (cw_ps < 0.05)))
        gw_rej = int(np.sum((r2s > 0) & (gw_ps < 0.05)))
        e_rej = int(np.sum((r2s > 0) & (e_maxs >= 20.0)))
        cw_lo, cw_hi = wilson_ci(cw_rej, n_reps)
        gt_lo, gt_hi = wilson_ci(gate_rej, n_reps)
        rows.append(
            {
                "model": model_name,
                "block": block,
                "dgp": dgp,
                "replications": n_reps,
                "cw_only_size": cw_rej / n_reps,
                "cw_wilson_low": cw_lo,
                "cw_wilson_high": cw_hi,
                "gate_joint_size": gate_rej / n_reps,
                "gate_wilson_low": gt_lo,
                "gate_wilson_high": gt_hi,
                "gw_gate_size": gw_rej / n_reps,
                "eprocess_gate_size": e_rej / n_reps,
                "median_r2_os": float(np.nanmedian(r2s)),
                "frac_r2_pos": float(np.mean(r2s > 0)),
            }
        )
        print(
            f"Size H0 | {model_name:12s} {block:2s} {dgp:9s} | CW={cw_rej/n_reps:.3f} | Gate={gate_rej/n_reps:.3f} | GW={gw_rej/n_reps:.3f} | E={e_rej/n_reps:.3f}",
            flush=True,
        )

    # Also simulate 4-candidate Holm family FWER under H0 (P/Ridge, PF/Ridge, P/RF, PF/RF)
    n_fam = 200
    def _one_fam_rep(rep: int):
        rng = np.random.default_rng(np.random.SeedSequence([202799, rep]))
        mu_y, sd_y = float(y.mean()), float(y.std(ddof=1))
        zy = (y - mu_y) / sd_y
        y_syn = mu_y + sd_y * rng.permutation(zy)
        r2_list, p_list = [], []
        for mname, X_mat in [("Ridge", X_p), ("Ridge", X_pf), ("RandomForest", X_p), ("RandomForest", X_pf)]:
            act, prd, bas = [], [], []
            for te_idx, tr_idx in windows:
                yt = y_syn[tr_idx]
                ym = float(yt.mean())
                mdl = _make_model(mname).fit(X_mat[tr_idx], yt)
                act.append(y_syn[te_idx])
                prd.append(float(mdl.predict(X_mat[te_idx : te_idx + 1])[0]))
                bas.append(ym)
            a, p, b = np.asarray(act), np.asarray(prd), np.asarray(bas)
            r2_list.append(r2_os(a, p, b))
            _, cp = newey_west_one_sided(clark_west_series(a, p, b), lag=3, dist="t")
            p_list.append(cp)
        hp = holm_adjust(p_list)
        any_unadj = any((r > 0 and p < 0.05) for r, p in zip(r2_list, p_list))
        any_holm = any((r > 0 and p < 0.05) for r, p in zip(r2_list, hp))
        return int(any_unadj), int(any_holm)

    fam_res = np.asarray(Parallel(n_jobs=6)(delayed(_one_fam_rep)(r) for r in range(1, n_fam + 1)))
    unadj_fwer = int(fam_res[:, 0].sum())
    holm_fwer = int(fam_res[:, 1].sum())
    u_lo, u_hi = wilson_ci(unadj_fwer, n_fam)
    h_lo, h_hi = wilson_ci(holm_fwer, n_fam)
    rows.append(
        {
            "model": "Family4_Unadj",
            "block": "P+PF",
            "dgp": "iid",
            "replications": n_fam,
            "cw_only_size": np.nan,
            "cw_wilson_low": np.nan,
            "cw_wilson_high": np.nan,
            "gate_joint_size": unadj_fwer / n_fam,
            "gate_wilson_low": u_lo,
            "gate_wilson_high": u_hi,
            "gw_gate_size": np.nan,
            "eprocess_gate_size": np.nan,
            "median_r2_os": np.nan,
            "frac_r2_pos": np.nan,
        }
    )
    rows.append(
        {
            "model": "Family4_Holm",
            "block": "P+PF",
            "dgp": "iid",
            "replications": n_fam,
            "cw_only_size": np.nan,
            "cw_wilson_low": np.nan,
            "cw_wilson_high": np.nan,
            "gate_joint_size": holm_fwer / n_fam,
            "gate_wilson_low": h_lo,
            "gate_wilson_high": h_hi,
            "gw_gate_size": np.nan,
            "eprocess_gate_size": np.nan,
            "median_r2_os": np.nan,
            "frac_r2_pos": np.nan,
        }
    )
    print(f"Family-4 FWER | Unadj={unadj_fwer/n_fam:.3f} | Holm={holm_fwer/n_fam:.3f}", flush=True)
    return pd.DataFrame(rows)


def run_horizon_power_curves(n_reps: int = 1000) -> pd.DataFrame:
    """Study B: Gate power across sample horizons T in {82, 180, 300, 600, 1000} and rho^2."""
    horizons = [82, 180, 300, 600, 1000]
    rho2_grid = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
    min_train = 72
    rows = []
    for T in horizons:
        total = min_train + T
        # Build expanding index once
        for r_idx, rho2 in enumerate(rho2_grid):
            rho = np.sqrt(rho2)
            noise_sd = np.sqrt(1.0 - rho2)
            single_ok = 0
            holm4_ok = 0  # Using Bonferroni/Holm strictest threshold alpha/4 = 0.0125 for 1-of-4 signal
            eproc_ok = 0
            r2_vals = []
            rng = np.random.default_rng(np.random.SeedSequence([202702, T, r_idx]))
            for _ in range(n_reps):
                x = rng.normal(size=total)
                # Mild heavy-tailed t(6) innovations scaled to unit variance (matching VALE3!)
                eps = rng.standard_t(df=6, size=total) * np.sqrt(4.0 / 6.0)
                y = 0.012 + 0.10 * (rho * x + noise_sd * eps)
                # Fast expanding-window closed-form Ridge via cumulative sums!
                cx = np.cumsum(x)
                cx2 = np.cumsum(x * x)
                cy = np.cumsum(y)
                cxy = np.cumsum(x * y)
                ks = np.arange(min_train, total)  # training size k predicts index k
                n_tr = ks.astype(float)
                xm = cx[ks - 1] / n_tr
                xv = np.maximum(cx2[ks - 1] / n_tr - xm * xm, 1e-12)
                xs = np.sqrt(xv)
                ym = cy[ks - 1] / n_tr
                cov_xy = (cxy[ks - 1] - n_tr * xm * ym) / xs
                # sum(z^2) = n_tr for population-std standardized z
                coef = cov_xy / (n_tr + 1.0)
                zt = (x[ks] - xm) / xs
                pred = ym + coef * zt
                act = y[ks]
                r2 = r2_os(act, pred, ym)
                cw_f = clark_west_series(act, pred, ym)
                _, cw_p = newey_west_one_sided(cw_f, lag=3, dist="t")
                e_fin = float(cw_eprocess(cw_f)[-1])
                r2_vals.append(r2)
                if r2 > 0 and cw_p < 0.05:
                    single_ok += 1
                if r2 > 0 and cw_p < 0.0125:
                    holm4_ok += 1
                if r2 > 0 and e_fin >= 20.0:
                    eproc_ok += 1
            lo, hi = wilson_ci(single_ok, n_reps)
            rows.append(
                {
                    "eval_T": T,
                    "rho2": rho2,
                    "replications": n_reps,
                    "power_single_cw": single_ok / n_reps,
                    "wilson_low": lo,
                    "wilson_high": hi,
                    "power_holm4_strict": holm4_ok / n_reps,
                    "power_eprocess": eproc_ok / n_reps,
                    "median_r2_os": float(np.median(r2_vals)),
                }
            )
        print(f"Horizon power OK: T={T}", flush=True)
    return pd.DataFrame(rows)


def run_decision_mapping_simulation(n_reps: int = 500) -> pd.DataFrame:
    """Study C: Compare 3-class decision layers under genuine signal rho^2 in [0, 0.20]."""
    X_p, _, y_real, windows = _load_vale_geometry()
    x = X_p[:, 0]
    zx = (x - x.mean()) / x.std(ddof=1)
    mu_y, sd_y = float(y_real.mean()), float(y_real.std(ddof=1))
    zy = (y_real - mu_y) / sd_y
    cutoff = 0.6745
    tc = 0.0025  # 25 bps one-way transaction cost
    rf_m = 0.008  # ~10% annual CDI monthly equivalent

    rho2_grid = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
    rows = []

    for r_idx, rho2 in enumerate(rho2_grid):
        rho = np.sqrt(rho2)
        noise_sd = np.sqrt(1.0 - rho2)
        agg = {
            name: {"dir_rate": [], "f1": [], "sharpe_net": [], "ann_ret_net": [], "turnover": []}
            for name in ["marginal", "forecast_dist", "cond_prob", "cost_zone"]
        }
        gate_passes = 0
        for rep in range(1, n_reps + 1):
            rng = np.random.default_rng(np.random.SeedSequence([202703, r_idx, rep]))
            y_syn = mu_y + sd_y * (rho * zx + noise_sd * rng.permutation(zy))
            act, pred, base = _closed_form_ridge_series(x, y_syn, windows, alpha=1.0)
            tr_sds = np.array([y_syn[tr_idx].std(ddof=1) for _, tr_idx in windows])
            act_cls = np.array([bucket_from_band(a, b, cutoff * s) for a, b, s in zip(act, base, tr_sds)])

            r2 = r2_os(act, pred, base)
            _, cw_p = newey_west_one_sided(clark_west_series(act, pred, base), lag=3, dist="t")
            if r2 > 0 and cw_p < 0.05:
                gate_passes += 1

            devs = pred - base
            # Construct the 4 strictly point-in-time mappings
            cls_map = {k: np.ones(len(act), dtype=int) for k in agg}
            for i in range(len(act)):
                cls_map["marginal"][i] = bucket_from_band(pred[i], base[i], cutoff * tr_sds[i])
                if i >= 12:
                    q25, q75 = np.quantile(devs[:i], [0.25, 0.75])
                    cls_map["forecast_dist"][i] = 0 if devs[i] < q25 else (2 if devs[i] > q75 else 1)
                elif i >= 4 and np.std(devs[:i], ddof=1) > 1e-8:
                    cls_map["forecast_dist"][i] = bucket_from_band(devs[i], float(np.mean(devs[:i])), cutoff * float(np.std(devs[:i], ddof=1)))
                p_up = float(norm.cdf(devs[i] / tr_sds[i]))
                cls_map["cond_prob"][i] = 2 if p_up >= 0.55 else (0 if p_up <= 0.45 else 1)
                ex = pred[i] - rf_m
                cls_map["cost_zone"][i] = 2 if ex > 2 * tc else (0 if ex < -2 * tc else 1)

            for name, pc in cls_map.items():
                agg[name]["dir_rate"].append(float(np.mean(pc != 1)))
                agg[name]["f1"].append(float(f1_score(act_cls, pc, labels=[0, 1, 2], average="macro")))
                # Long-only with WAIT = hold previous position (start in cash)
                pos = 0.0
                rets = []
                turns = []
                for i in range(len(act)):
                    target_pos = 1.0 if pc[i] == 2 else (0.0 if pc[i] == 0 else pos)
                    turn = abs(target_pos - pos)
                    r_net = target_pos * act[i] + (1.0 - target_pos) * rf_m - turn * tc
                    rets.append(r_net)
                    turns.append(turn)
                    pos = target_pos
                rets_a = np.asarray(rets)
                ex_r = rets_a - rf_m
                sd_ex = float(ex_r.std(ddof=1))
                sharpe = float(np.sqrt(12.0) * ex_r.mean() / sd_ex) if sd_ex > 1e-10 else 0.0
                ann_ret = float(np.prod(1.0 + rets_a) ** (12.0 / len(rets_a)) - 1.0)
                agg[name]["sharpe_net"].append(sharpe)
                agg[name]["ann_ret_net"].append(ann_ret)
                agg[name]["turnover"].append(float(np.mean(turns)))

        for name, d in agg.items():
            rows.append(
                {
                    "rho2": rho2,
                    "mapping": name,
                    "replications": n_reps,
                    "gate_approval_rate": gate_passes / n_reps,
                    "mean_directional_rate": float(np.mean(d["dir_rate"])),
                    "mean_directional_months_of_82": float(82.0 * np.mean(d["dir_rate"])),
                    "mean_macro_f1": float(np.mean(d["f1"])),
                    "mean_net_sharpe_25bps": float(np.mean(d["sharpe_net"])),
                    "mean_net_ann_return_25bps": float(np.mean(d["ann_ret_net"])),
                    "mean_monthly_turnover": float(np.mean(d["turnover"])),
                }
            )
        print(f"Decision mapping sim OK: rho2={rho2:.3f}", flush=True)
    return pd.DataFrame(rows)


def run_sequential_gate_simulation(n_reps: int = 2000) -> pd.DataFrame:
    """Study D: Repeated promotion testing on overlapping expanding windows under H0 and H1.

    Simulates a live operational deployment starting after initial T_0 = 36 OOS months
    and running through T_max = 120 OOS months (84 months = 7 years of live re-auditing!).
    Compares schedules:
      - single_shot (only at T_max=120)
      - annual (every 12 months, 8 looks)
      - semiannual (every 6 months, 15 looks)
      - quarterly (every 3 months, 29 looks)
      - monthly (every 1 month, 85 looks)
      - ks_drift (re-evaluated whenever KS test p < 0.05 on adjacent 6m feature windows)
    Compares governance policies:
      1. naive_cw:         R2_OS > 0 and p_CW < 0.05 at any look
      2. hysteresis_2:     R2_OS > 0 and p_CW < 0.05 on two consecutive looks
      3. obf_spending:     R2_OS > 0 and p_CW < delta_alpha_k (Lan-DeMets O'Brien-Fleming spending)
      4. eprocess_anytime: R2_OS > 0 and E_t >= 1/0.05 = 20 (self-normalized Clark-West e-process)
    """
    min_train = 72
    t0_eval = 36
    t_max_eval = 120
    total = min_train + t_max_eval
    rho2_grid = [0.0, 0.02, 0.05, 0.10]

    schedules = {
        "single_shot": [t_max_eval],
        "annual": list(range(t0_eval, t_max_eval + 1, 12)),
        "semiannual": list(range(t0_eval, t_max_eval + 1, 6)),
        "quarterly": list(range(t0_eval, t_max_eval + 1, 3)),
        "monthly": list(range(t0_eval, t_max_eval + 1, 1)),
    }
    # Precompute Lan-DeMets OBF incremental alpha thresholds for each fixed schedule
    obf_thresholds = {}
    for sname, looks in schedules.items():
        prev_spend = 0.0
        th = []
        for t in looks:
            spend = obrien_fleming_spending(t / t_max_eval, alpha=0.05)
            th.append(max(1e-12, spend - prev_spend))
            prev_spend = spend
        obf_thresholds[sname] = th

    rows = []
    for r_idx, rho2 in enumerate(rho2_grid):
        rho = np.sqrt(rho2)
        noise_sd = np.sqrt(1.0 - rho2)
        rng = np.random.default_rng(np.random.SeedSequence([202704, r_idx]))

        counts = {
            (sname, pol): 0
            for sname in [*schedules.keys(), "ks_drift"]
            for pol in ["naive_cw", "hysteresis_2", "obf_spending", "eprocess_anytime"]
        }
        ks_look_counts = []

        for _ in range(n_reps):
            x = rng.normal(size=total)
            # Mildly heavy-tailed t(6) innovations matching VALE3
            eps = rng.standard_t(df=6, size=total) * np.sqrt(4.0 / 6.0)
            y = 0.012 + 0.10 * (rho * x + noise_sd * eps)

            # Fast expanding-window closed-form Ridge over all t_max_eval steps
            cx = np.cumsum(x)
            cx2 = np.cumsum(x * x)
            cy = np.cumsum(y)
            cxy = np.cumsum(x * y)
            ks = np.arange(min_train, total)
            n_tr = ks.astype(float)
            xm = cx[ks - 1] / n_tr
            xs = np.sqrt(np.maximum(cx2[ks - 1] / n_tr - xm * xm, 1e-12))
            ym = cy[ks - 1] / n_tr
            coef = ((cxy[ks - 1] - n_tr * xm * ym) / xs) / (n_tr + 1.0)
            pred = ym + coef * ((x[ks] - xm) / xs)
            act = y[ks]

            cw_f = clark_west_series(act, pred, ym)
            e_path = cw_eprocess(cw_f)
            eb2_cum = np.cumsum(np.square(act - ym))
            em2_cum = np.cumsum(np.square(act - pred))

            # Precompute CW p-value at every look t in [t0_eval .. t_max_eval]
            p_at = {}
            r2_at = {}
            e_at = {}
            for t in range(t0_eval, t_max_eval + 1):
                r2_at[t] = float(1.0 - em2_cum[t - 1] / eb2_cum[t - 1])
                _, p_at[t] = newey_west_one_sided(cw_f[:t], lag=3, dist="t")
                e_at[t] = float(e_path[t - 1])

            # Evaluate fixed schedules
            for sname, looks in schedules.items():
                th_list = obf_thresholds[sname]
                naive_pass = False
                hyst_pass = False
                obf_pass = False
                eproc_pass = False
                consec = 0
                for t, d_alpha in zip(looks, th_list):
                    passed_naive = r2_at[t] > 0 and p_at[t] < 0.05
                    if passed_naive:
                        naive_pass = True
                        consec += 1
                    else:
                        consec = 0
                    if consec >= 2:
                        hyst_pass = True
                    if r2_at[t] > 0 and p_at[t] < d_alpha:
                        obf_pass = True
                    if r2_at[t] > 0 and e_at[t] >= 20.0:
                        eproc_pass = True
                counts[(sname, "naive_cw")] += int(naive_pass)
                counts[(sname, "hysteresis_2")] += int(hyst_pass)
                counts[(sname, "obf_spending")] += int(obf_pass)
                counts[(sname, "eprocess_anytime")] += int(eproc_pass)

            # Evaluate KS-drift-triggered retraining schedule (always include initial check at t0_eval + whenever KS p < 0.05 on adjacent 6m feature windows)
            ks_looks = [t0_eval]
            for t in range(t0_eval + 1, t_max_eval + 1):
                idx_now = min_train + t - 1
                w_cur = x[idx_now - 5 : idx_now + 1]
                w_prv = x[idx_now - 11 : idx_now - 5]
                if ks_2samp(w_cur, w_prv).pvalue < 0.05:
                    ks_looks.append(t)
            ks_look_counts.append(len(ks_looks))
            prev_spend = 0.0
            naive_p, hyst_p, obf_p, e_p = False, False, False, False
            consec = 0
            for t in ks_looks:
                spend = obrien_fleming_spending(t / t_max_eval, alpha=0.05)
                d_alpha = max(1e-12, spend - prev_spend)
                prev_spend = spend
                ok = r2_at[t] > 0 and p_at[t] < 0.05
                if ok:
                    naive_p = True
                    consec += 1
                else:
                    consec = 0
                if consec >= 2:
                    hyst_p = True
                if r2_at[t] > 0 and p_at[t] < d_alpha:
                    obf_p = True
                if r2_at[t] > 0 and e_at[t] >= 20.0:
                    e_p = True
            counts[("ks_drift", "naive_cw")] += int(naive_p)
            counts[("ks_drift", "hysteresis_2")] += int(hyst_p)
            counts[("ks_drift", "obf_spending")] += int(obf_p)
            counts[("ks_drift", "eprocess_anytime")] += int(e_p)

        mean_ks_looks = float(np.mean(ks_look_counts))
        for sname in [*schedules.keys(), "ks_drift"]:
            n_looks = len(schedules[sname]) if sname in schedules else mean_ks_looks
            for pol in ["naive_cw", "hysteresis_2", "obf_spending", "eprocess_anytime"]:
                c = counts[(sname, pol)]
                lo, hi = wilson_ci(c, n_reps)
                rows.append(
                    {
                        "rho2": rho2,
                        "schedule": sname,
                        "mean_looks": n_looks,
                        "policy": pol,
                        "replications": n_reps,
                        "ever_approved_rate": c / n_reps,
                        "wilson_low": lo,
                        "wilson_high": hi,
                    }
                )
        print(f"Sequential gate sim OK: rho2={rho2:.3f} (mean KS looks={mean_ks_looks:.1f})", flush=True)
    return pd.DataFrame(rows)


def main():
    out_dir = V2_OUTPUT / "simulations"
    out_dir.mkdir(parents=True, exist_ok=True)

    size_df = run_cw_size_audit(n_reps_fast=1000, n_reps_slow=200)
    size_df.to_csv(out_dir / "cw_model_size_audit.csv", index=False)

    hz_df = run_horizon_power_curves(n_reps=1000)
    hz_df.to_csv(out_dir / "horizon_power_curves.csv", index=False)

    map_df = run_decision_mapping_simulation(n_reps=500)
    map_df.to_csv(out_dir / "decision_mapping_simulation.csv", index=False)

    seq_df = run_sequential_gate_simulation(n_reps=2000)
    seq_df.to_csv(out_dir / "sequential_gate_simulation.csv", index=False)
    print("All 4 v2 simulation studies completed!", flush=True)


if __name__ == "__main__":
    main()

