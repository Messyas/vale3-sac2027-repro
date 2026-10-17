"""Export the five paper tables from calculated results as CSV and booktabs LaTeX."""

import numpy as np
import pandas as pd

from vale3repro import config

OUT = config.OUTPUT / "tables"


def variables():
    return pd.DataFrame(
        [
            (
                "Peer miner return",
                "Average monthly return of US-listed BHP and RIO",
                "Last US close before the B3 decision",
            ),
            (
                "Operating margin",
                "TTM operating income / TTM revenue",
                "Day after CVM receipt",
            ),
            (
                "Cash flow to assets",
                "TTM operating cash flow / total assets",
                "Day after CVM receipt",
            ),
            (
                "Revenue growth",
                "TTM revenue / previous TTM revenue - 1",
                "Day after CVM receipt",
            ),
            (
                "Target",
                "VALE3 adjusted return to the following month-end close",
                "Following month-end close",
            ),
        ],
        columns=["variable", "definition", "available_at"],
    )


def schemes():
    frame = pd.read_csv(config.OUTPUT / "distribution/schemes.csv")
    rows = []
    for row in frame.itertuples():
        values = list(map(float, row.probabilities_percent.split(" / ")))
        item = dict(scheme=row.scheme, cut_points=row.cuts)
        item.update({f"class_{i + 1}_percent": value for i, value in enumerate(values)})
        rows.append(item)
    return pd.DataFrame(rows)


def primary_table():
    metrics = pd.read_csv(config.REPRODUCED / "metrics.csv")
    intervals = pd.read_csv(config.OUTPUT / "supplementary/r2os_bootstrap.csv")
    rows = []
    for period in ["retrospective", "2026_check"]:
        for block, model in [
            ("P", "Ridge"),
            ("P", "Forest"),
            ("PF", "Ridge"),
            ("PF", "Forest"),
        ]:
            row = metrics[
                (metrics.period == period)
                & (metrics.block == block)
                & (metrics.model == model)
            ].iloc[0]
            ci = intervals[
                (intervals.block == block) & (intervals.model == model)
            ].iloc[0]
            rows.append(
                dict(
                    period=period,
                    configuration=f"{block} / {model}",
                    n=int(row.n),
                    mae=row.mae,
                    rmse=row.rmse,
                    r2_os=row.r2_os,
                    ci_low=ci.ci95_block6_low if period == "retrospective" else np.nan,
                    ci_high=ci.ci95_block6_high
                    if period == "retrospective"
                    else np.nan,
                    cw_p=row.cw_p_one_sided if period == "retrospective" else np.nan,
                    macro_f1=row.macro_f1,
                    sideways=int(row.predicted_sideways),
                )
            )
        rows.append(
            dict(
                period=period,
                configuration="Historical mean",
                n=int(row.n),
                mae=row.baseline_mae,
                rmse=row.baseline_rmse,
                r2_os=0,
            )
        )
    return pd.DataFrame(rows)


def additional_table():
    metrics = pd.read_csv(config.OUTPUT / "exploratory/regressors/metrics.csv")
    rows = []
    for block in ["P", "PF"]:
        for model in ["OLS", "kNN", "Tree", "SVR", "MLP"]:
            row = metrics[
                (metrics.period == "retrospective")
                & (metrics.block == block)
                & (metrics.model == model)
            ].iloc[0]
            rows.append(
                dict(
                    block=block,
                    model=model,
                    r2_os=row.r2_os,
                    ci_low=row.ci_low,
                    ci_high=row.ci_high,
                    cw_p=row.cw_p_one_sided,
                    macro_f1=row.macro_f1,
                    sideways=int(row.predicted_sideways),
                )
            )
    return pd.DataFrame(rows)


def earlier_table():
    summary = pd.read_csv(config.OUTPUT / "exploratory/earlier_summary.csv")
    metrics = pd.read_csv(config.OUTPUT / "exploratory/classifiers.csv")
    rows = []
    for protocol in ["original", "point-in-time"]:
        for scheme in config.STUDY["exploratory"]["classifier_schemes"]:
            row = summary[
                (summary.protocol == protocol)
                & (summary.scheme == scheme)
                & (summary.block == "full")
            ].iloc[0]
            group = metrics[
                (metrics.protocol == protocol)
                & (metrics.scheme == scheme)
                & (metrics.block == "full")
            ]
            rows.append(
                dict(
                    protocol=protocol,
                    scheme=scheme,
                    majority_accuracy=float(
                        group.loc[group.model == "Majority", "accuracy"].iloc[0]
                    ),
                    best_accuracy=float(
                        group.loc[group.model != "Majority", "accuracy"].max()
                    ),
                    majority_f1=row.majority_f1,
                    median_f1=row.median_f1,
                    best_f1=row.best_f1,
                    best_model=row.best_model,
                )
            )
    return pd.DataFrame(rows)


def escape(value):
    text = str(value)
    for old, new in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("_", r"\_"),
        ("#", r"\#"),
    ]:
        text = text.replace(old, new)
    return text


def cell(value, column):
    if pd.isna(value):
        return "--"
    if isinstance(value, (float, np.floating)):
        if column in ["r2_os", "ci_low", "ci_high"]:
            return f"{100 * value:.1f}" + r"\%"
        if column in ["n", "sideways"]:
            return str(int(value))
        if column in ["mae", "rmse"]:
            return f"{value:.4f}"
        if column.endswith("_percent"):
            return f"{value:.1f}"
        return f"{value:.3f}"
    return escape(value)


def export(frame, number):
    frame.to_csv(OUT / f"table{number}.csv", index=False, lineterminator="\r\n")
    lines = [
        r"\begin{tabular}{" + "l" * len(frame.columns) + "}",
        r"\toprule",
        " & ".join(escape(c.replace("_", " ")) for c in frame.columns) + r" \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(
            " & ".join(cell(value, column) for value, column in zip(row, frame.columns))
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (OUT / f"table{number}.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for number, factory in enumerate(
        [variables, schemes, primary_table, additional_table, earlier_table], 1
    ):
        export(factory(), number)
    print("Exported Tables 1-5 as CSV and LaTeX", flush=True)
