"""Volatility regime diagnostics and realized class-share analysis across assets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

from vale3repro.v2 import V2_CONFIG, V2_OUTPUT, V2_PROCESSED


def bucket_from_band(value: float, center: float, half_width: float) -> int:
    if value < center - half_width:
        return 0
    if value >= center + half_width:
        return 2
    return 1


def ewma_volatility(returns: np.ndarray, lam: float = 0.94) -> float:
    """RiskMetrics-style exponentially weighted volatility on past returns."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 2:
        return np.nan
    centered = r - r.mean()
    var = float(np.var(centered[: min(12, len(centered))], ddof=1))
    for x in centered:
        var = lam * var + (1.0 - lam) * (x * x)
    return float(np.sqrt(max(var, 1e-12)))


def analyze_asset_regimes(
    df: pd.DataFrame,
    asset: str,
    min_train: int = 72,
    retrospect_through: str = "2025-12",
    cutoff: float = 0.6745,
) -> dict:
    """Compare full-sample vs. expanding vs. rolling-36m vs. EWMA realized class shares."""
    sub = df[df["asset"] == asset].dropna(subset=["next_month_return", "decision_date", "label_available_at"]).copy()
    sub = sub.sort_values("decision_date").reset_index(drop=True)
    # Full sample shares
    y_all = sub["next_month_return"].to_numpy(dtype=float)
    m_all, sd_all = float(y_all.mean()), float(y_all.std(ddof=1))
    cls_all = np.array([bucket_from_band(v, m_all, cutoff * sd_all) for v in y_all])
    counts_all = np.bincount(cls_all, minlength=3)

    # Expanding vs rolling-36m vs EWMA over retrospective evaluation window
    cut = sub[sub["month"].dt.to_period("M") <= pd.Period(retrospect_through, freq="M")]
    exp_sds, roll_sds, ewma_sds = [], [], []
    cls_exp, cls_roll, cls_ewma, eval_y = [], [], [], []
    pre_y = None

    for row in cut.itertuples():
        train = cut[(cut.decision_date < row.decision_date) & (cut.label_available_at <= row.decision_date)]
        if len(train) < min_train:
            continue
        if pre_y is None:
            pre_y = train["next_month_return"].to_numpy(dtype=float)
        tr_y = train["next_month_return"].to_numpy(dtype=float)
        y = float(row.next_month_return)
        eval_y.append(y)

        # 1. Expanding window
        m_e, sd_e = float(tr_y.mean()), float(tr_y.std(ddof=1))
        exp_sds.append(sd_e)
        cls_exp.append(bucket_from_band(y, m_e, cutoff * sd_e))

        # 2. Rolling 36-month window
        tr_r = tr_y[-36:]
        m_r, sd_r = float(tr_r.mean()), float(tr_r.std(ddof=1))
        roll_sds.append(sd_r)
        cls_roll.append(bucket_from_band(y, m_r, cutoff * sd_r))

        # 3. EWMA volatility (lambda=0.94) with expanding mean
        sd_w = ewma_volatility(tr_y, lam=0.94)
        ewma_sds.append(sd_w)
        cls_ewma.append(bucket_from_band(y, m_e, cutoff * sd_w))

    eval_arr = np.asarray(eval_y, dtype=float)
    sd_eval = float(eval_arr.std(ddof=1))
    mean_exp_sd = float(np.mean(exp_sds))
    ratio = sd_eval / mean_exp_sd
    gauss_pred_sideways = float(2.0 * norm.cdf(cutoff / ratio) - 1.0)

    c_exp = np.bincount(cls_exp, minlength=3)
    c_roll = np.bincount(cls_roll, minlength=3)
    c_ewma = np.bincount(cls_ewma, minlength=3)
    n_eval = len(eval_arr)

    return {
        "asset": asset,
        "n_full": len(y_all),
        "n_eval": n_eval,
        "full_sd": sd_all,
        "pre_eval_sd": float(pre_y.std(ddof=1)) if pre_y is not None else np.nan,
        "train_exp_mean_sd": mean_exp_sd,
        "eval_sd": sd_eval,
        "sd_ratio_eval_to_train": ratio,
        "full_sideways_share": float(counts_all[1] / len(y_all)),
        "exp_down_share": float(c_exp[0] / n_eval),
        "exp_sideways_share": float(c_exp[1] / n_eval),
        "exp_up_share": float(c_exp[2] / n_eval),
        "exp_sideways_binom_p": float(binomtest(int(c_exp[1]), n_eval, 0.5).pvalue),
        "gaussian_predicted_sideways": gauss_pred_sideways,
        "roll36_sideways_share": float(c_roll[1] / n_eval),
        "roll36_mean_sd": float(np.mean(roll_sds)),
        "ewma_sideways_share": float(c_ewma[1] / n_eval),
        "ewma_mean_sd": float(np.mean(ewma_sds)),
    }


def main() -> pd.DataFrame:
    df = pd.read_csv(
        V2_PROCESSED / "panel_monthly_cvm.csv",
        parse_dates=["month", "decision_date", "label_available_at"],
    )
    hcfg = V2_CONFIG["horizons"]["monthly_cvm"]
    cutoff = V2_CONFIG["inference"]["cutoff"]
    rows = []
    for asset in df["asset"].unique():
        rows.append(
            analyze_asset_regimes(
                df,
                asset,
                min_train=hcfg["min_train"],
                retrospect_through=hcfg["retrospect_through"],
                cutoff=cutoff,
            )
        )
    out_df = pd.DataFrame(rows)
    out_dir = V2_OUTPUT / "volatility"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_dir / "volatility_regimes.csv", index=False)
    print(out_df[["asset", "train_exp_mean_sd", "eval_sd", "sd_ratio_eval_to_train", "exp_sideways_share", "gaussian_predicted_sideways", "roll36_sideways_share", "ewma_sideways_share"]].to_string(index=False))
    return out_df


if __name__ == "__main__":
    main()

