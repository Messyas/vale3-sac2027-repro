"""Statistical tests, multiple-testing adjustments, and sequential promotion gates for v2."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2, norm, t as student_t
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error


def clark_west_series(
    actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray
) -> np.ndarray:
    """Return Clark-West (2007) adjusted squared-error loss differentials f_t.

    Algebraically:
        f_t = (y_t - ybar_t)^2 - [(y_t - yhat_t)^2 - (yhat_t - ybar_t)^2]
            = (y_t - ybar_t)^2 - (y_t - yhat_t)^2 + (yhat_t - ybar_t)^2
            = 2 * (y_t - ybar_t) * (yhat_t - ybar_t).
    """
    y = np.asarray(actual, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    ybar = np.asarray(baseline, dtype=float)
    return np.square(y - ybar) - np.square(y - yhat) + np.square(yhat - ybar)


def newey_west_variance(values: np.ndarray, lag: int = 3) -> float:
    """Bartlett-kernel HAC long-run variance estimator."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n <= 1:
        return np.nan
    centered = x - x.mean()
    long_var = float(np.dot(centered, centered) / n)
    max_lag = min(int(lag), n - 1)
    for k in range(1, max_lag + 1):
        cov = float(np.dot(centered[k:], centered[:-k]) / n)
        long_var += 2.0 * (1.0 - k / (lag + 1.0)) * cov
    return long_var


def newey_west_one_sided(
    values: np.ndarray, lag: int = 3, dist: str = "t"
) -> tuple[float, float]:
    """One-sided HAC test for positive mean of a loss-differential series."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n <= lag + 2:
        return np.nan, np.nan
    long_var = newey_west_variance(x, lag=lag)
    if not np.isfinite(long_var) or long_var <= 0:
        return np.nan, np.nan
    stat = float(x.mean() / np.sqrt(long_var / n))
    if dist == "norm":
        p = float(norm.sf(stat))
    else:
        p = float(student_t.sf(stat, n - 1))
    return stat, p


def giacomini_white_unconditional(
    actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray, lag: int = 3
) -> tuple[float, float]:
    """Unconditional Diebold-Mariano / Giacomini-White (2006) one-sided test on raw MSE diff."""
    y = np.asarray(actual, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    ybar = np.asarray(baseline, dtype=float)
    diff = np.square(y - ybar) - np.square(y - yhat)
    return newey_west_one_sided(diff, lag=lag, dist="norm")


def giacomini_white_conditional(
    actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray
) -> tuple[float, float]:
    """Conditional Giacomini-White (2006) Wald test with instrument h_t = [1, d_{t-1}]."""
    y = np.asarray(actual, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    ybar = np.asarray(baseline, dtype=float)
    d = np.square(y - ybar) - np.square(y - yhat)
    if len(d) < 10:
        return np.nan, np.nan
    # Z_t = d_t * h_t where h_t = [1, d_{t-1}]
    z = np.column_stack([d[1:], d[1:] * d[:-1]])
    n = z.shape[0]
    zbar = z.mean(axis=0)
    omega = (z.T @ z) / n
    try:
        stat = float(n * zbar @ np.linalg.pinv(omega) @ zbar)
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    p = float(chi2.sf(stat, df=2))
    return stat, p


def r2_os(actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray) -> float:
    y = np.asarray(actual, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    ybar = np.asarray(baseline, dtype=float)
    denom = float(np.square(y - ybar).sum())
    if denom <= 0:
        return np.nan
    return float(1.0 - np.square(y - yhat).sum() / denom)


def block_bootstrap_r2os(
    actual: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray,
    block_len: int = 6,
    n_boot: int = 5000,
    seed: int = 2027,
) -> tuple[float, float, float]:
    """Circular block bootstrap 95% CI and one-sided p-value P*(R2_OS <= 0)."""
    y = np.asarray(actual, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    ybar = np.asarray(baseline, dtype=float)
    eb2 = np.square(y - ybar)
    em2 = np.square(y - yhat)
    n = len(y)
    if n < 6 or eb2.sum() <= 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    indices = ((starts[:, :, None] + np.arange(block_len)) % n).reshape(n_boot, -1)[:, :n]
    denom = eb2[indices].sum(axis=1)
    valid = denom > 0
    ratios = 1.0 - em2[indices[valid]].sum(axis=1) / denom[valid]
    low, high = np.quantile(ratios, [0.025, 0.975])
    # Center-shifted null bootstrap p-value for R2_OS > 0:
    # Under H0 (equal MSE), subtract observed loss differential mean from paired diff
    diff = eb2 - em2
    diff_centered = diff - diff.mean()
    boot_means = diff_centered[indices].mean(axis=1)
    p_boot = float(np.mean(boot_means >= diff.mean()))
    return float(low), float(high), p_boot


def holm_adjust(pvalues: list[float] | np.ndarray) -> list[float]:
    valid = [(i, float(p)) for i, p in enumerate(pvalues) if np.isfinite(p)]
    adjusted = [np.nan] * len(pvalues)
    highest = 0.0
    m = len(valid)
    for rank, (i, p) in enumerate(sorted(valid, key=lambda q: q[1])):
        highest = max(highest, min(1.0, p * (m - rank)))
        adjusted[i] = highest
    return adjusted


def bh_adjust(pvalues: list[float] | np.ndarray) -> list[float]:
    """Benjamini-Hochberg FDR adjustment for multi-asset panels."""
    valid = [(i, float(p)) for i, p in enumerate(pvalues) if np.isfinite(p)]
    adjusted = [np.nan] * len(pvalues)
    m = len(valid)
    if m == 0:
        return adjusted
    ordered = sorted(valid, key=lambda q: q[1], reverse=True)
    lowest = 1.0
    for rev_rank, (i, p) in enumerate(ordered):
        rank = m - rev_rank
        lowest = min(lowest, min(1.0, p * m / rank))
        adjusted[i] = lowest
    return adjusted


def obrien_fleming_spending(info_frac: float, alpha: float = 0.05) -> float:
    """Lan-DeMets O'Brien-Fleming cumulative alpha-spending function in (0, 1]."""
    s = float(np.clip(info_frac, 1e-9, 1.0))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    return float(min(alpha, 2.0 * norm.sf(z / np.sqrt(s))))


def cw_eprocess(
    f_values: np.ndarray,
    lambda_grid: tuple[float, ...] = (0.05, 0.10, 0.20, 0.35, 0.50),
    burn_in: int = 12,
    clip_z: float = 6.0,
) -> np.ndarray:
    """Anytime-valid self-normalized mixture e-process on Clark-West series f_t.

    Uses predictable past RMS scaling s_{t-1} and the de la Pena (1999) / Wang & Ramdas (2023)
    exponential supermartingale factor exp(lam * u_t - 0.5 * lam^2 * u_t^2), averaged over
    a fixed mixture grid of betting parameters lam > 0. Under H0 (conditionally symmetric
    martingale difference f_t), E_t is a nonnegative supermartingale with E[E_t] <= 1, so
    P(exists t: E_t >= 1/alpha) <= alpha at arbitrary stopping/retraining times.
    """
    f = np.asarray(f_values, dtype=float)
    n = len(f)
    if n == 0:
        return np.array([], dtype=float)
    lams = np.asarray(lambda_grid, dtype=float)
    log_e = np.zeros(len(lams), dtype=float)
    e_path = np.ones(n, dtype=float)
    sq_sum = 0.0
    for idx in range(n):
        val = f[idx]
        if idx >= burn_in and sq_sum > 0:
            scale = np.sqrt(sq_sum / idx)
            u = float(np.clip(val / scale, -clip_z, clip_z))
            log_e = log_e + lams * u - 0.5 * (lams**2) * (u**2)
            # Numerically stable mean of exp(log_e)
            m_log = float(np.max(log_e))
            e_path[idx] = float(np.exp(m_log) * np.mean(np.exp(log_e - m_log)))
        sq_sum += val * val
    return e_path


def score_forecasts(
    actual: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray,
    actual_class: np.ndarray | None = None,
    predicted_class: np.ndarray | None = None,
    lag: int = 3,
    n_boot: int = 0,
    block_len: int = 6,
    seed: int = 2027,
) -> dict:
    """Compute complete statistical metrics for a single forecast series."""
    y = np.asarray(actual, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    ybar = np.asarray(baseline, dtype=float)
    cw_f = clark_west_series(y, yhat, ybar)
    cw_t, cw_p = newey_west_one_sided(cw_f, lag=lag, dist="t")
    _, cw_p_lag0 = newey_west_one_sided(cw_f, lag=0, dist="norm")
    gw_t, gw_p = giacomini_white_unconditional(y, yhat, ybar, lag=lag)
    e_path = cw_eprocess(cw_f)
    e_final = float(e_path[-1]) if len(e_path) else 1.0
    e_max = float(np.max(e_path)) if len(e_path) else 1.0

    out = {
        "n": len(y),
        "mae": float(mean_absolute_error(y, yhat)),
        "rmse": float(np.sqrt(mean_squared_error(y, yhat))),
        "baseline_mae": float(mean_absolute_error(y, ybar)),
        "baseline_rmse": float(np.sqrt(mean_squared_error(y, ybar))),
        "r2_os": r2_os(y, yhat, ybar),
        "cw_t": cw_t,
        "cw_p_one_sided": cw_p,
        "cw_p_lag0_norm": cw_p_lag0,
        "gw_t": gw_t,
        "gw_p_one_sided": gw_p,
        "e_value_final": e_final,
        "e_value_max": e_max,
        "prediction_sd": float(np.std(yhat - ybar, ddof=1)) if len(y) > 1 else np.nan,
    }
    if n_boot > 0:
        ci_lo, ci_hi, p_boot = block_bootstrap_r2os(
            y, yhat, ybar, block_len=block_len, n_boot=n_boot, seed=seed
        )
        out["ci95_low"] = ci_lo
        out["ci95_high"] = ci_hi
        out["boot_p_one_sided"] = p_boot
    if actual_class is not None and predicted_class is not None:
        ac = np.asarray(actual_class, dtype=int)
        pc = np.asarray(predicted_class, dtype=int)
        out["macro_f1"] = float(
            f1_score(ac, pc, labels=[0, 1, 2], average="macro", zero_division=0)
        )
        out["predicted_down"] = int((pc == 0).sum())
        out["predicted_sideways"] = int((pc == 1).sum())
        out["predicted_up"] = int((pc == 2).sum())
    return out


def evaluate_family_gate(
    metrics_rows: list[dict], alpha: float = 0.05
) -> list[dict]:
    """Apply unified Holm-adjusted promotion gate across M candidate configurations."""
    pvals = [r["cw_p_one_sided"] for r in metrics_rows]
    holm_p = holm_adjust(pvals)
    enriched = []
    for row, hp in zip(metrics_rows, holm_p):
        rec = dict(row)
        rec["cw_p_holm"] = hp
        rec["gate_single_approved"] = bool(
            np.isfinite(rec["r2_os"])
            and rec["r2_os"] > 0
            and np.isfinite(rec["cw_p_one_sided"])
            and rec["cw_p_one_sided"] < alpha
        )
        rec["gate_holm_approved"] = bool(
            np.isfinite(rec["r2_os"])
            and rec["r2_os"] > 0
            and np.isfinite(hp)
            and hp < alpha
        )
        rec["gate_eprocess_approved"] = bool(
            np.isfinite(rec["r2_os"])
            and rec["r2_os"] > 0
            and np.isfinite(rec.get("e_value_final", np.nan))
            and rec["e_value_final"] >= (len(metrics_rows) / alpha)
        )
        enriched.append(rec)
    return enriched

