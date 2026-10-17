"""Statistical functions from the frozen evaluation, without numerical changes."""

import numpy as np
from scipy.stats import t as student_t
from vale3repro import config
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error


def bucket(value, mean, std):
    return int(
        np.digitize(
            value,
            [
                mean - config.STUDY["inference"]["cutoff"] * std,
                mean + config.STUDY["inference"]["cutoff"] * std,
            ],
        )
    )


def nw_one_sided_p(values, lag=None):
    """One-sided t tail for the CW adjusted loss mean, HAC/Bartlett variance."""
    if lag is None:
        lag = config.STUDY["inference"]["nw_lags"]
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n <= lag + 2:
        return np.nan, np.nan
    centered = x - x.mean()
    long_var = np.dot(centered, centered) / n
    for k in range(1, min(lag, n - 1) + 1):
        covariance = np.dot(centered[k:], centered[:-k]) / n
        long_var += 2 * (1 - k / (lag + 1)) * covariance
    if long_var <= 0:
        return np.nan, np.nan
    stat = x.mean() / np.sqrt(long_var / n)
    return float(stat), float(student_t.sf(stat, n - 1))


def holm(pvalues):
    valid = [(i, float(p)) for i, p in enumerate(pvalues) if np.isfinite(p)]
    adjusted = [np.nan] * len(pvalues)
    highest = 0.0
    for rank, (i, p) in enumerate(sorted(valid, key=lambda q: q[1])):
        highest = max(highest, min(1.0, p * (len(valid) - rank)))
        adjusted[i] = highest
    return adjusted


def score(group):
    base_error = group.actual - group.baseline
    model_error = group.actual - group.predicted
    baseline_mspe = np.square(base_error).sum()
    cw_adjusted = (
        np.square(base_error)
        - np.square(model_error)
        + np.square(group.predicted - group.baseline)
    )
    stat, p = nw_one_sided_p(cw_adjusted)
    return dict(
        n=len(group),
        mae=mean_absolute_error(group.actual, group.predicted),
        rmse=np.sqrt(mean_squared_error(group.actual, group.predicted)),
        r2_os=1 - np.square(model_error).sum() / baseline_mspe,
        baseline_mae=mean_absolute_error(group.actual, group.baseline),
        baseline_rmse=np.sqrt(mean_squared_error(group.actual, group.baseline)),
        macro_f1=f1_score(
            group.actual_class,
            group.predicted_class,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        ),
        cw_t=stat,
        cw_p_one_sided=p,
        predicted_down=int(group.predicted_class.eq(0).sum()),
        predicted_sideways=int(group.predicted_class.eq(1).sum()),
        predicted_up=int(group.predicted_class.eq(2).sum()),
    )
