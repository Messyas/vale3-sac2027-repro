"""Compute distribution diagnostics on the 176 next-month targets."""

import json

import numpy as np
import pandas as pd
from scipy import stats

from vale3repro import config


def calculate(data):
    values = data.next_month_return.dropna()
    n, mean, sd = len(values), float(values.mean()), float(values.std(ddof=1))
    cutoff = config.STUDY["inference"]["cutoff"]
    lower, upper = mean - cutoff * sd, mean + cutoff * sd
    classes = np.digitize(values, [lower, upper])
    counts = np.bincount(classes, minlength=3)
    jb, sw = stats.jarque_bera(values), stats.shapiro(values)
    df, location, scale = stats.t.fit(values)
    gaussian = 1 + stats.norm.ppf(0.75) ** 2 / 2
    empirical = 0.75 * 0.25 / stats.norm.pdf(stats.norm.ppf(0.75)) ** 2
    result = dict(
        n=n,
        mean=mean,
        std=sd,
        autocorrelation_lag1=float(values.autocorr(1)),
        skew=float(stats.skew(values)),
        excess_kurtosis=float(stats.kurtosis(values)),
        jarque_bera=float(jb.statistic),
        jarque_bera_p=float(jb.pvalue),
        shapiro_w=float(sw.statistic),
        shapiro_p=float(sw.pvalue),
        down_share=float(counts[0] / n),
        sideways_share=float(counts[1] / n),
        up_share=float(counts[2] / n),
        sideways_n=int(counts[1]),
        central_binomial_p=float(stats.binomtest(int(counts[1]), n, 0.5).pvalue),
        student_df=float(df),
        student_location=float(location),
        student_scale=float(scale),
        student_fitted_central_mass=float(
            stats.t.cdf(upper, df, loc=location, scale=scale)
            - stats.t.cdf(lower, df, loc=location, scale=scale)
        ),
        student_central_mass=float(
            2 * stats.t.cdf(cutoff * np.sqrt(df / (df - 2)), df) - 1
        ),
        gaussian_cut_variance=float(gaussian),
        empirical_cut_variance=float(empirical),
        variance_increase=float(empirical / gaussian - 1),
        gaussian_se_n72=float(np.sqrt(gaussian / config.MIN_TRAIN)),
        empirical_se_n72=float(np.sqrt(empirical / config.MIN_TRAIN)),
        phi1=float(stats.norm.cdf(1)),
        phi2=float(stats.norm.cdf(2)),
        z75=float(stats.norm.ppf(0.75)),
        z95=float(stats.norm.ppf(0.95)),
        peer_same_month_corr=float(data.vale_return_1m.corr(data.peer_miner_return_1m)),
        peer_next_month_corr=float(
            data.next_month_return.corr(data.peer_miner_return_1m)
        ),
        iron_next_month_corr=float(data.next_month_return.corr(data.iron_return_1m)),
        corr95_band=float(1.96 / np.sqrt(n)),
    )
    return result


def main():
    data = pd.read_csv(config.DATASET)
    result = calculate(data)
    out = config.OUTPUT / "distribution"
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    schemes = {
        "one_sigma": [-1, 1],
        "quartile": [-0.6745, 0.6745],
        "one_two_sigma": [-2, -1, 1, 2],
        "five_class": [-1.6449, -0.6745, 0.6745, 1.6449],
        "one_ninetyfive": [-1.6449, -1, 1, 1.6449],
        "quartile_two_sigma": [-2, -0.6745, 0.6745, 2],
    }
    rows = []
    for name, cuts in schemes.items():
        probabilities = np.diff(stats.norm.cdf([-np.inf, *cuts, np.inf]))
        item = dict(
            scheme=name,
            cuts=" / ".join(map(str, cuts)),
            probabilities_percent=" / ".join(f"{100 * p:.4f}" for p in probabilities),
        )
        item.update(
            {f"class_{i + 1}": float(value) for i, value in enumerate(probabilities)}
        )
        rows.append(item)
    pd.DataFrame(rows).to_csv(out / "schemes.csv", index=False)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
