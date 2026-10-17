"""Render the seven retained paper figures at 300 dpi with anonymous metadata."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy import stats
from vale3repro import config

BLUE, ORANGE, INK, INK2, GRAY, GRID = (
    "#2a78d6",
    "#eb6834",
    "#0b0b0b",
    "#52514e",
    "#9a9893",
    "#e4e3df",
)
NAMES = [
    "fig01_architecture_column.png",
    "fig02_discretization_wide.png",
    "fig03_vale3_series.png",
    "fig04_correlations.png",
    "fig07_forecast_bands.png",
    "fig08_leakage.png",
    "fig09_gate_power.png",
]


def save(fig, name):
    config.FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        config.FIGURES / name,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Software": None},
    )
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(8.4, 10.4))
    ax.set(xlim=(-0.3, 8.5), ylim=(-0.7, 11.7))
    ax.axis("off")
    w, h = 3.35, 2.12
    positions = {
        1: (0, 9),
        2: (0, 6.15),
        3: (0, 3.3),
        4: (0, 0.45),
        5: (4.55, 0.45),
        6: (4.55, 3.3),
        7: (4.55, 6.15),
        8: (4.55, 9),
    }
    content = [
        (
            "Data sources",
            "Yahoo adjusted prices\nCVM consolidated filings\nFRED: diagnostics only",
        ),
        ("Collection", "Public-source downloads\norigin, UTC time and SHA-256"),
        (
            "Data engineering",
            "Monthly decision rows\npoint-in-time availability\ntarget availability audit",
        ),
        (
            "Training",
            "Expanding window\nminimum 72 known targets\nfixed model settings",
        ),
        (
            "Promotion gate",
            "R²_OS > 0 and CW p < 0.05\nagainst historical mean\nregister approved model",
        ),
        ("Prediction API", "Approved model forecast\notherwise: no signal"),
        ("Decision bot", "UP: BUY / DOWN: SELL\nSIDEWAYS or no signal: WAIT"),
        (
            "Dashboard",
            "Signal or no signal\ngate metrics and history\ndrift monitoring",
        ),
    ]
    for number, (title, body) in enumerate(content, 1):
        x, y = positions[number]
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=0.12",
                facecolor="#fff5ef" if number == 5 else "#f4f7fb",
                edgecolor=ORANGE if number == 5 else BLUE,
                linewidth=2 if number == 5 else 1.5,
            )
        )
        ax.text(
            x + w / 2,
            y + h - 0.35,
            f"{number}. {title}",
            ha="center",
            va="top",
            weight="bold",
            fontsize=12,
        )
        ax.text(
            x + w / 2,
            y + h - 0.95,
            body,
            ha="center",
            va="top",
            fontsize=10.1,
            color=INK2,
            linespacing=1.5,
        )

    def arrow(a, b, **kwargs):
        ax.add_patch(
            FancyArrowPatch(
                a,
                b,
                arrowstyle="-|>",
                mutation_scale=16,
                shrinkA=0,
                shrinkB=0,
                linewidth=1.6,
                color=INK2,
                **kwargs,
            )
        )

    for a, b in [(1, 2), (2, 3), (3, 4)]:
        x, y = positions[a]
        xx, yy = positions[b]
        arrow((x + w / 2, y), (xx + w / 2, yy + h))
    arrow((w, 0.45 + h / 2), (4.55, 0.45 + h / 2))
    for a, b in [(5, 6), (6, 7), (7, 8)]:
        x, y = positions[a]
        xx, yy = positions[b]
        arrow((x + w / 2, y + h), (xx + w / 2, yy))
    # Retraining returns below the U-shaped data-to-decision flow.
    ax.plot(
        [7.9, 8.25, 8.25, 1.675, 1.675],
        [10.06, 10.06, -0.2, -0.2, 0.45],
        color=ORANGE,
        linestyle="--",
        linewidth=1.5,
    )
    ax.annotate(
        "",
        (1.675, 0.45),
        (1.675, 0.05),
        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.5, shrinkA=0, shrinkB=0),
    )
    ax.text(
        4.2,
        -0.48,
        "Drift monitoring -> gated retraining",
        ha="center",
        color=ORANGE,
        fontsize=10,
    )
    save(fig, NAMES[0])


def discretization(data):
    values = data.next_month_return.dropna()
    z = (values - values.mean()) / values.std(ddof=1)
    x = np.linspace(-3.5, 3.5, 1000)
    cut = config.STUDY["inference"]["cutoff"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    ax = axes[0]
    for left, right, color in [
        (-3.5, -cut, ORANGE),
        (-cut, cut, GRAY),
        (cut, 3.5, BLUE),
    ]:
        part = x[(x >= left) & (x <= right)]
        ax.fill_between(part, stats.norm.pdf(part), color=color, alpha=0.7)
    ax.plot(x, stats.norm.pdf(x), color=INK, lw=1.6)
    for xpos, text in [(-1.45, "Down\n25%"), (0, "Sideways\n50%"), (1.45, "Up\n25%")]:
        ax.text(xpos, 0.075 if xpos else 0.18, text, ha="center", fontsize=11)
    ax.set_title("(a) Gaussian cuts at ±0.6745 SD")
    ax = axes[1]
    bins = np.unique(np.r_[np.linspace(-3.5, 3.5, 25), -cut, cut])
    heights, edges = np.histogram(z, bins=bins, density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    colors = np.where(centers < -cut, ORANGE, np.where(centers > cut, BLUE, GRAY))
    ax.bar(
        centers,
        heights,
        width=np.diff(edges),
        color=colors,
        alpha=0.7,
        edgecolor="white",
        linewidth=0.4,
    )
    ax.plot(x, stats.norm.pdf(x), color=INK, lw=1.7, label="Gaussian")
    # The paper compares a Student reference in units of its own standard deviation.
    df = json.loads((config.OUTPUT / "distribution/numbers.json").read_text())[
        "student_df"
    ]
    ax.plot(
        x,
        stats.t.pdf(x, df, scale=np.sqrt((df - 2) / df)),
        color=ORANGE,
        lw=1.7,
        ls="--",
        label=f"Student t ({df:.2f} df)",
    )
    counts = np.bincount(np.digitize(z, [-cut, cut]), minlength=3) / len(z) * 100
    ax.set_title(f"(b) VALE3 targets (n = {len(z)})")
    ax.text(
        0.5,
        0.94,
        " / ".join(f"{c:.1f}%" for c in counts),
        transform=ax.transAxes,
        ha="center",
        va="top",
    )
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, 0.84))
    for ax in axes:
        for edge in [-cut, cut]:
            ax.axvline(edge, color=INK2, ls=":", lw=1)
        ax.set(
            xlim=(-3.5, 3.5),
            ylim=(0, 0.56),
            xlabel="Return in standard-deviation units",
            ylabel="Density",
        )
    save(fig, NAMES[1])


def series(data):
    s = data.set_index("month").vale_return_1m.dropna()
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.7), sharex=True)
    axes[0].plot(s.index, 100 * (1 + s).cumprod(), color=BLUE, lw=2)
    axes[0].set(yscale="log", ylabel="Total-return index\n(Dec 2011 = 100)")
    axes[0].set_yticks([25, 50, 100, 200, 400])
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1].bar(s.index, 100 * s, width=22, color=np.where(s >= 0, BLUE, ORANGE))
    axes[1].axhline(0, color=INK2, lw=1)
    axes[1].set(ylabel="Monthly return (%)", xlabel="Month")
    save(fig, NAMES[2])


def correlations():
    d = json.loads((config.OUTPUT / "distribution/numbers.json").read_text())
    vals = [
        d[k]
        for k in [
            "peer_same_month_corr",
            "peer_next_month_corr",
            "iron_next_month_corr",
        ]
    ]
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    band = d["corr95_band"]
    ax.axhspan(-band, band, color=GRID, alpha=0.7, zorder=0)
    ax.bar(range(3), vals, width=0.55, color=[BLUE, GRAY, GRAY])
    for i, value in enumerate(vals):
        ax.text(
            i,
            value + (0.025 if value > 0 else -0.025),
            f"{value:+.3f}",
            ha="center",
            va="bottom" if value > 0 else "top",
        )
    ax.axhline(0, color=INK2, lw=1)
    ax.set(
        xticks=range(3),
        xticklabels=[
            "VALE3 vs peers\nsame month",
            "Next-month VALE3\nvs peers",
            "Next-month VALE3\nvs lagged iron ore",
        ],
        ylabel="Pearson correlation",
        ylim=(-0.3, 0.9),
    )
    ax.text(
        2.45, band + 0.015, "95% band: ±1.96/√n", ha="right", fontsize=10, color=INK2
    )
    save(fig, NAMES[3])


def forecast_bands():
    p = pd.read_csv(config.REPRODUCED / "predictions.csv", parse_dates=["month"])
    data = pd.read_csv(
        config.DATASET, parse_dates=["month", "decision_date", "label_available_at"]
    )
    data = data.dropna(
        subset=[
            "peer_miner_return_1m",
            "operating_margin_ttm",
            "cash_flow_to_assets_ttm",
            "revenue_growth_yoy",
            "next_month_return",
        ]
    )
    p = p[(p.block == "P") & (p.model == "Ridge")].sort_values("month")
    low, high = [], []
    for row in p.itertuples():
        decision = data[data.month == row.month].iloc[0].decision_date
        train = data[
            (data.decision_date < decision) & (data.label_available_at <= decision)
        ].next_month_return
        mean, sd = train.mean(), train.std(ddof=1)
        half = config.STUDY["inference"]["cutoff"] * sd
        low.append(100 * (mean - half))
        high.append(100 * (mean + half))
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    ax.fill_between(
        p.month,
        low,
        high,
        color=GRID,
        step="mid",
        label="Sideways band (training mean ± 0.6745 SD)",
    )
    ax.bar(
        p.month,
        p.actual * 100,
        width=20,
        color=GRAY,
        label="Observed next-month return",
    )
    ax.plot(p.month, p.predicted * 100, color=BLUE, lw=2, label="P / Ridge forecast")
    ax.axhline(0, color=INK2, lw=1)
    ax.set(ylabel="Return (%)", xlabel="Decision month", ylim=(-20, 38))
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    save(fig, NAMES[4])


def leakage():
    d = pd.read_csv(config.OUTPUT / "supplementary/leakage.csv")
    vals = d.r2_os.to_numpy() * 100
    fig, ax = plt.subplots(figsize=(9.4, 5.3))
    ax.bar(range(2), vals, width=0.55, color=[BLUE, ORANGE])
    ax.axhline(0, color=INK2, lw=1)
    for i, value in enumerate(vals):
        ax.text(
            i,
            value + (1.5 if value > 0 else -1.5),
            f"{value:+.1f}%",
            ha="center",
            va="bottom" if value > 0 else "top",
        )
    ax.set(
        xticks=range(2),
        xticklabels=[
            "Available at decision\n(legitimate)",
            "Same month as target\n(look-ahead)",
        ],
        ylabel="Out-of-sample R² (%)",
        ylim=(-10, 62),
    )
    save(fig, NAMES[5])


def gate_power():
    d = pd.read_csv(config.OUTPUT / "supplementary/gate_operating_characteristic.csv")
    rates = d.approval_rate.to_numpy()
    positions = np.arange(len(d))
    errors = np.vstack(
        [rates - d.wilson95_low.to_numpy(), d.wilson95_high.to_numpy() - rates]
    )
    fig, ax = plt.subplots(figsize=(10, 5.3))
    ax.axvspan(0.72, 2.28, color=GRID, alpha=0.65)
    ax.text(
        1.5,
        0.95,
        "0.4-1% literature range",
        ha="center",
        va="top",
        fontsize=10,
        color=INK2,
    )
    ax.errorbar(
        positions,
        rates,
        yerr=errors,
        color=BLUE,
        marker="o",
        lw=2,
        capsize=5,
        label="Gate approval (95% Wilson CI)",
    )
    ax.axhline(0.05, color=GRAY, ls="--", label="5% nominal level")
    ax.set(
        xticks=positions,
        xticklabels=[f"{100 * x:g}%" for x in d.rho2],
        ylim=(0, 1.04),
        xlim=(-0.3, 6.3),
        xlabel="True R² in synthetic data",
        ylabel="Probability of gate approval",
    )
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.25), fontsize=10)
    save(fig, NAMES[6])


def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": GRID,
            "axes.labelcolor": INK,
            "text.color": INK,
        }
    )
    data = pd.read_csv(config.DATASET, parse_dates=["month"])
    architecture()
    discretization(data)
    series(data)
    correlations()
    forecast_bands()
    leakage()
    gate_power()
    print("Rendered seven retained paper figures at 300 dpi", flush=True)
