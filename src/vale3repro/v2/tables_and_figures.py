"""Generate publication-grade v2 tables (CSV + LaTeX booktabs) and 300-dpi figures."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.stats import norm

from vale3repro.v2 import V2_FIGURES, V2_OUTPUT, V2_PROCESSED, V2_TABLES

BLUE = "#2a78d6"
ORANGE = "#eb6834"
TEAL = "#1b9e77"
PURPLE = "#7570b3"
RED = "#d95f02"
INK = "#0b0b0b"
INK2 = "#52514e"
GRAY = "#9a9893"
GRID = "#e4e3df"


def _setup_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": GRID,
            "axes.labelcolor": INK,
            "text.color": INK,
        }
    )


def _save_fig(fig, name: str):
    V2_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        V2_FIGURES / name,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Software": None},
    )
    plt.close(fig)


def _esc(val) -> str:
    s = str(val)
    for old, new in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(old, new)
    return s


def _write_booktabs(df: pd.DataFrame, stem: str, col_fmt: dict[str, callable] | None = None, align: str | None = None):
    V2_TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(V2_TABLES / f"{stem}.csv", index=False)
    col_fmt = col_fmt or {}
    al = align or ("l" + "r" * (len(df.columns) - 1))
    lines = [
        r"\begin{tabular}{" + al + "}",
        r"\toprule",
        " & ".join(_esc(c) for c in df.columns) + r" \\",
        r"\midrule",
    ]
    for row in df.itertuples(index=False, name=None):
        cells = []
        for col, val in zip(df.columns, row):
            if pd.isna(val):
                cells.append("--")
            elif col in col_fmt:
                cells.append(col_fmt[col](val))
            elif isinstance(val, (float, np.floating)):
                cells.append(f"{val:.3f}")
            else:
                cells.append(_esc(val))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (V2_TABLES / f"{stem}.tex").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# FIGURES
# ---------------------------------------------------------------------------

def fig_architecture():
    fig, ax = plt.subplots(figsize=(8.6, 10.6))
    ax.set(xlim=(-0.3, 8.7), ylim=(-0.8, 11.8))
    ax.axis("off")
    w, h = 3.5, 2.15
    pos = {
        1: (0, 9.1),
        2: (0, 6.2),
        3: (0, 3.3),
        4: (0, 0.4),
        5: (4.7, 0.4),
        6: (4.7, 3.3),
        7: (4.7, 6.2),
        8: (4.7, 9.1),
    }
    boxes = [
        ("Data Sources (15 Assets)", "Yahoo adjusted prices (2005-2026)\nCVM DFP/ITR (14 CD_CVM)\nBCB SGS CDI/Selic risk-free"),
        ("Point-in-Time Engineering", "Strict decision & filing lags\nLagged US peers, TTM accounting\nMulti-horizon (monthly & weekly)"),
        ("Model Training", "Expanding window (min 72m / 156w)\nEconometric (ARIMAX/GARCH)\n& ML (Ridge/ENet/RF/GB/Ens.)"),
        ("Candidate Registry", "Out-of-sample forecast logs\nInner CV / BIC tuning only\nZero evaluation-period leakage"),
        ("Sequential Promotion Gate", "R²_OS > 0 & Holm CW p < α\n+ Sequential control (OBF /\nAnytime-valid e-process)"),
        ("Decoupled Decision Layer", "Forecast-dist / GARCH prob /\nCost-aware dead-zone (not\nmarginal ±0.6745σ_y!)"),
        ("Execution & Fallback", "Approved: BUY / WAIT(hold) / SELL\nRejected: fallback to CDI cash\nor Fixed Rule (SMA-10m / CVM)"),
        ("Monitoring & Audit", "KS drift detection (6m windows)\nNet-of-cost Sharpe & CER audit\nTriggers sequential re-gating"),
    ]
    for i, (title, body) in enumerate(boxes, 1):
        x, y = pos[i]
        is_gate = i in (5, 6)
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0,rounding_size=0.12",
                facecolor="#fff5ef" if i == 5 else ("#eefaf6" if i == 6 else "#f4f7fb"),
                edgecolor=ORANGE if i == 5 else (TEAL if i == 6 else BLUE),
                linewidth=2.0 if is_gate else 1.4,
            )
        )
        ax.text(x + w / 2, y + h - 0.30, f"{i}. {title}", ha="center", va="top", weight="bold", fontsize=11)
        ax.text(x + w / 2, y + h - 0.85, body, ha="center", va="top", fontsize=9.5, color=INK2, linespacing=1.45)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, shrinkA=0, shrinkB=0, lw=1.6, color=INK2))

    for a, b in [(1, 2), (2, 3), (3, 4)]:
        x, y = pos[a]
        xx, yy = pos[b]
        arrow((x + w / 2, y), (xx + w / 2, yy + h))
    arrow((w, 0.4 + h / 2), (4.7, 0.4 + h / 2))
    for a, b in [(5, 6), (6, 7), (7, 8)]:
        x, y = pos[a]
        xx, yy = pos[b]
        arrow((x + w / 2, y + h), (xx + w / 2, yy))
    ax.plot([8.2, 8.5, 8.5, 1.75, 1.75], [10.17, 10.17, -0.22, -0.22, 0.4], color=ORANGE, ls="--", lw=1.5)
    ax.annotate("", (1.75, 0.4), (1.75, 0.0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.5, shrinkA=0, shrinkB=0))
    ax.text(4.35, -0.52, "KS drift / periodic retraining -> sequential anytime-valid re-gating", ha="center", color=ORANGE, fontsize=9.8)
    _save_fig(fig, "fig_v2_01_architecture.png")


def fig_volatility_regimes(vol_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # Left: Volatility ratio vs expanding sideways share + Gaussian theoretical curve
    ax = axes[0]
    r_grid = np.linspace(0.58, 1.32, 200)
    gauss_curve = 2.0 * norm.cdf(0.6745 / r_grid) - 1.0
    ax.plot(r_grid, 100 * gauss_curve, color=INK, lw=1.8, ls="--", label=r"Gaussian theory: $2\Phi(0.6745/r)-1$")
    ax.axhline(50.0, color=GRAY, ls=":", lw=1.1)
    ax.axvline(1.0, color=GRAY, ls=":", lw=1.1)

    colors = {"mining_steel": ORANGE, "b3_liquid": BLUE, "indices": TEAL}
    labels_done = set()
    label_offsets = {
        "USIM5": (0.0, 1.8),
        "PRIO3": (-0.032, -2.5),
        "GGBR4": (-0.015, 2.0),
        "CSNA3": (-0.042, -0.3),
        "VALE3": (0.005, -2.9),
        "PETR4": (0.015, 2.0),
        "BBAS3": (0.035, 1.3),
        "AXIA3": (0.040, -1.6),
        "IBOV": (0.0, 1.8),
        "ITUB4": (0.0, 1.7),
        "BBDC4": (0.0, 1.8),
        "B3SA3": (-0.012, -2.6),
        "ABEV3": (0.032, 1.2),
        "WEGE3": (-0.025, 1.8),
        "DJI": (0.032, -1.8),
    }
    for row in vol_df.itertuples():
        c = colors.get(row.cluster, BLUE)
        lbl = {"mining_steel": "Mining & Steel", "b3_liquid": "B3 Cross-Sector", "indices": "Market Indices"}.get(row.cluster, row.cluster)
        ax.scatter(
            row.sd_ratio_eval_to_train,
            100 * row.exp_sideways_share,
            color=c,
            s=65,
            zorder=4,
            label=lbl if lbl not in labels_done else None,
        )
        labels_done.add(lbl)
        dx, dy = label_offsets.get(row.asset, (0.0, 1.5))
        ax.annotate(row.asset, (row.sd_ratio_eval_to_train + dx, 100 * row.exp_sideways_share + dy), fontsize=8.0, ha="center", color=INK)
    ax.set(
        xlabel=r"Volatility ratio $r = \sigma_{\mathrm{eval}} / \bar{\sigma}_{\mathrm{train}}$",
        ylabel="Realized sideways share (%)",
        title="(a) Volatility shifts explain realized sideways drift",
        xlim=(0.58, 1.32),
        ylim=(32, 79),
    )
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Right: Expanding vs Rolling-36m vs EWMA sideways share sorted by expanding share
    ax = axes[1]
    s = vol_df.sort_values("exp_sideways_share", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(s))
    ax.axvline(50.0, color=INK, ls="--", lw=1.3, label="50% nominal target")
    ax.scatter(100 * s["exp_sideways_share"], y_pos, color=ORANGE, s=55, marker="o", label="Expanding SD", zorder=4)
    ax.scatter(100 * s["roll36_sideways_share"], y_pos, color=BLUE, s=55, marker="s", label="Rolling-36m SD", zorder=4)
    ax.scatter(100 * s["ewma_sideways_share"], y_pos, color=TEAL, s=55, marker="^", label="EWMA SD", zorder=4)
    for i, r in s.iterrows():
        lo = 100 * min(r.exp_sideways_share, r.roll36_sideways_share, r.ewma_sideways_share)
        hi = 100 * max(r.exp_sideways_share, r.roll36_sideways_share, r.ewma_sideways_share)
        ax.plot([lo, hi], [i, i], color=GRAY, lw=1.0, zorder=2)
    ax.set(
        yticks=y_pos,
        yticklabels=s["asset"],
        xlabel="Realized sideways share (%)",
        title="(b) Adaptive volatility (Rolling/EWMA) reduces regime lag",
        xlim=(32, 78),
    )
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    _save_fig(fig, "fig_v2_02_volatility_regimes.png")


def fig_cw_size_audit(size_df: pd.DataFrame):
    sub = size_df[~size_df["model"].str.startswith("Family4")].copy().reset_index(drop=True)
    sub["label"] = sub["model"] + " (" + sub["block"] + ", " + sub["dgp"] + ")"
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    y_pos = np.arange(len(sub))
    ax.axvline(5.0, color=INK, ls="--", lw=1.3, label="5% nominal level")
    ax.errorbar(
        100 * sub["cw_only_size"],
        y_pos + 0.16,
        xerr=100 * np.maximum(0.0, np.vstack([sub["cw_only_size"] - sub["cw_wilson_low"], sub["cw_wilson_high"] - sub["cw_only_size"]])),
        fmt="o", color=ORANGE, capsize=3, lw=1.4, label="CW test alone (p < 0.05)",
    )
    ax.errorbar(
        100 * sub["gate_joint_size"],
        y_pos - 0.16,
        xerr=100 * np.maximum(0.0, np.vstack([sub["gate_joint_size"] - sub["gate_wilson_low"], sub["gate_wilson_high"] - sub["gate_joint_size"]])),
        fmt="s", color=BLUE, capsize=3, lw=1.4, label="Joint gate (R²_OS > 0 & CW p < 0.05)",
    )
    ax.scatter(100 * sub["gw_gate_size"], y_pos - 0.16, color=TEAL, marker="^", s=45, zorder=5, label="Giacomini-White gate")
    ax.set(
        yticks=y_pos,
        yticklabels=sub["label"],
        xlabel="Empirical Type I error rate under H₀ (%)",
        title="Finite-sample size of Clark-West and promotion gate across model families",
        xlim=(-0.5, max(12.0, 100 * float(sub["cw_wilson_high"].max()) + 2.0)),
    )
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    _save_fig(fig, "fig_v2_03_cw_size_audit.png")


def fig_horizon_power(hz_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    palette = {82: ORANGE, 180: BLUE, 300: PURPLE, 600: TEAL, 1000: INK}
    ax.axvspan(0.4, 1.0, color=GRID, alpha=0.75, label="0.4-1.0% monthly literature range")
    ax.axhline(80.0, color=GRAY, ls="--", lw=1.2, label="80% power target")
    ax.axhline(5.0, color=GRAY, ls=":", lw=1.1)
    for T, g in hz_df.groupby("eval_T", sort=True):
        g = g.sort_values("rho2")
        ax.plot(
            100 * g["rho2"],
            100 * g["power_single_cw"],
            marker="o",
            lw=2.0,
            color=palette.get(T, BLUE),
            label=f"T = {T} ({T/12:.1f} yrs monthly)",
        )
    ax.set(
        xlabel="True signal strength R² (%)",
        ylabel="Gate approval probability (%)",
        title="Statistical power of the promotion gate across evaluation horizons",
        xlim=(-0.2, 10.3),
        ylim=(0, 104),
    )
    ax.legend(frameon=False, loc="lower right", fontsize=8.8)
    _save_fig(fig, "fig_v2_04_horizon_power.png")


def fig_decision_mapping(map_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    styles = {
        "marginal": ("Marginal (±0.6745 σ_y, v1)", ORANGE, "o", "--"),
        "forecast_dist": ("Forecast distribution (25/75%)", BLUE, "s", "-"),
        "cond_prob": ("Conditional prob. (0.45/0.55)", TEAL, "^", "-"),
        "cost_zone": ("Cost-aware dead-zone (±50 bps)", PURPLE, "D", "-"),
    }
    for m, (lbl, col, mk, ls) in styles.items():
        g = map_df[map_df["mapping"] == m].sort_values("rho2")
        axes[0].plot(100 * g["rho2"], 100 * g["mean_directional_rate"], color=col, marker=mk, ls=ls, lw=2.0, label=lbl)
        axes[1].plot(100 * g["rho2"], g["mean_net_sharpe_25bps"], color=col, marker=mk, ls=ls, lw=2.0, label=lbl)

    axes[0].set(
        xlabel="True signal strength R² (%)",
        ylabel="Directional signals issued (% of months)",
        title="(a) Marginal cuts suppress signals even at R² = 5-10%",
        ylim=(-2, 102),
    )
    axes[1].axhline(0.0, color=GRAY, ls=":", lw=1.1)
    axes[1].set(
        xlabel="True signal strength R² (%)",
        ylabel="Net annualized Sharpe ratio (25 bps costs)",
        title="(b) Net economic utility by decision layer",
    )
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID, fontsize=8.3, loc="lower right", bbox_to_anchor=(0.99, 0.16))
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    _save_fig(fig, "fig_v2_05_decision_mapping.png")


def fig_sequential_gate(seq_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    sched_order = ["single_shot", "annual", "semiannual", "quarterly", "monthly", "ks_drift"]
    sched_labels = ["Single\n(1)", "Annual\n(8)", "Semi-ann.\n(15)", "Quarterly\n(29)", "Monthly\n(85)", "KS Drift\n(adapt.)"]
    pol_styles = {
        "naive_cw": ("Naive repeated CW (α=0.05)", ORANGE, "o"),
        "hysteresis_2": ("2-step confirmation", PURPLE, "^"),
        "obf_spending": ("Lan-DeMets OBF spending", BLUE, "s"),
        "eprocess_anytime": ("Anytime-valid e-process", TEAL, "D"),
    }

    # Left: H0 cumulative false promotion rate
    h0 = seq_df[seq_df["rho2"] == 0.0]
    x = np.arange(len(sched_order))
    axes[0].axhline(5.0, color=INK, ls="--", lw=1.3, label="5% nominal FWER")
    for pol, (lbl, col, mk) in pol_styles.items():
        vals = [100 * float(h0[(h0["schedule"] == s) & (h0["policy"] == pol)]["ever_approved_rate"].iloc[0]) for s in sched_order]
        axes[0].plot(x, vals, marker=mk, lw=2.0, color=col, label=lbl)
    axes[0].set(
        xticks=x,
        xticklabels=sched_labels,
        ylabel="Cumulative false-promotion rate under H₀ (%)",
        title="(a) Repeated testing inflates FPR; sequential gates control it",
        ylim=(0, max(25.0, 100 * float(h0["ever_approved_rate"].max()) + 4.0)),
    )
    axes[0].legend(frameon=False, fontsize=8.3, loc="upper left")

    # Right: Power at rho2=0.05 across schedules
    h1 = seq_df[seq_df["rho2"] == 0.05]
    for pol, (lbl, col, mk) in pol_styles.items():
        vals = [100 * float(h1[(h1["schedule"] == s) & (h1["policy"] == pol)]["ever_approved_rate"].iloc[0]) for s in sched_order]
        axes[1].plot(x, vals, marker=mk, lw=2.0, color=col, label=lbl)
    axes[1].set(
        xticks=x,
        xticklabels=sched_labels,
        ylabel="Cumulative approval rate at true R² = 5% (%)",
        title="(b) Detection power vs. repeated-testing control (R² = 5%)",
        ylim=(0, 104),
    )
    axes[1].legend(frameon=False, fontsize=8.3, loc="lower right")
    _save_fig(fig, "fig_v2_06_sequential_gate.png")


def fig_multiasset_r2os(m_cvm: pd.DataFrame, m_long: pd.DataFrame, m_week: pd.DataFrame):
    retro = m_cvm[(m_cvm["period"] == "retrospective") & (m_cvm["block"] == "PM")].copy()
    models = ["Ridge", "RidgeCV", "ElasticNet", "ARIMAX", "SARIMAX", "GARCH_ARX", "RandomForest", "GradBoost", "Ensemble"]
    piv = retro.pivot(index="asset", columns="model", values="r2_os").reindex(columns=models) * 100.0
    # Order assets by cluster & mean R2
    order = [a for a in ["VALE3", "GGBR4", "CSNA3", "USIM5", "PETR4", "PRIO3", "AXIA3", "WEGE3", "ABEV3", "B3SA3", "ITUB4", "BBDC4", "BBAS3", "IBOV", "DJI"] if a in piv.index]
    piv = piv.reindex(order)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax = axes[0]
    ax.grid(False)
    mat = np.clip(piv.to_numpy(dtype=float), -20.0, 10.0)
    im = ax.imshow(mat, cmap="RdBu", norm=TwoSlopeNorm(vmin=-20.0, vcenter=0.0, vmax=10.0), aspect="auto")
    ax.set(
        xticks=np.arange(len(models)),
        xticklabels=models,
        yticks=np.arange(len(order)),
        yticklabels=order,
        title="(a) Out-of-sample R² (%) across 15 assets (Block PM, 2019-2025)",
    )
    plt.setp(ax.get_xticklabels(), rotation=32, ha="right", fontsize=8.8)
    for i in range(len(order)):
        for j in range(len(models)):
            v = piv.iloc[i, j]
            if np.isfinite(v):
                txt = f"{v:+.1f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color="white" if v < -12 or v > 6.5 else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("R²_OS (%, centered at 0)", fontsize=8.5)

    # Right panel: Best R2_OS per asset across the 3 horizons (row-aligned with left panel!)
    ax2 = axes[1]
    y_pos = np.arange(len(order))
    ax2.axvline(0.0, color=INK, ls="--", lw=1.2)
    for hz_df, col, mk, lbl in [
        (m_cvm[m_cvm["period"] == "retrospective"], BLUE, "o", "Monthly 2019-25 (T~82)"),
        (m_long[m_long["period"] == "retrospective"], TEAL, "s", "Monthly 2011-25 (T~180)"),
        (m_week[m_week["period"] == "retrospective"], ORANGE, "^", "Weekly 2015-25 (T~570)"),
    ]:
        best_r2 = hz_df.groupby("asset")["r2_os"].max() * 100.0
        holm_ok = hz_df.groupby("asset")["gate_holm_approved"].any()
        xs = [best_r2.get(a, np.nan) for a in order]
        ax2.scatter(xs, y_pos, color=col, marker=mk, s=55, label=lbl, zorder=4)
        for yi, a in enumerate(order):
            if holm_ok.get(a, False) and np.isfinite(xs[yi]):
                ax2.scatter([xs[yi]], [yi], facecolors="none", edgecolors=INK, s=130, lw=1.5, zorder=5)
    ax2.set(
        yticks=y_pos,
        yticklabels=order,
        xlabel="Best model R²_OS per asset (%)",
        title="(b) Best R²_OS by horizon (ring = Holm gate pass)",
    )
    ax2.invert_yaxis()
    ax2.legend(frameon=False, fontsize=8.2, loc="lower right")
    _save_fig(fig, "fig_v2_07_multiasset_r2os.png")


def fig_economic_backtest(bt_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
    keep = [
        ("Buy_and_Hold", "Buy & Hold", INK),
        ("Cash_CDI", "Cash / CDI", GRAY),
        ("Fixed_SMA10m", "Fixed rule: SMA-10m", TEAL),
        ("Fixed_Fundamentalist", "Fixed rule: CVM Fund.", "#66a61e"),
        ("Naive_Contrarian", "Naive: Contrarian (1m)", ORANGE),
        ("Naive_Momentum1m", "Naive: Momentum (1m)", "#e7298a"),
        ("Naive_RandomMonkey", "Naive: Random Monkey", "#a6761d"),
        ("ML_PMEnsemble_Marginal", "Un-gated ML (Marginal)", "#9ecae1"),
        ("ML_PMEnsemble_ForecastDist", "Un-gated ML (FcstDist)", BLUE),
        ("ML_PMEnsemble_CostZone", "Un-gated ML (CostZone)", PURPLE),
        ("Gated_ML_FallbackCDI", "Gated ML (Fallback CDI)", "#08519c"),
        ("Gated_ML_FallbackFund", "Gated ML (Fallback CVM)", "#006d2c"),
    ]
    s25 = bt_df[bt_df["cost_bps"] == 25].groupby("strategy", as_index=False).agg(
        med_sharpe=("sharpe", "median"),
        q25_sharpe=("sharpe", lambda x: np.quantile(x, 0.25)),
        q75_sharpe=("sharpe", lambda x: np.quantile(x, 0.75)),
        med_ann=("ann_return", "median"),
    )
    s25 = s25.set_index("strategy")
    rows = [(k, lbl, col) for k, lbl, col in keep if k in s25.index]
    y_pos = np.arange(len(rows))
    vals = [float(s25.loc[k, "med_sharpe"]) for k, _, _ in rows]
    lo = [float(s25.loc[k, "med_sharpe"] - s25.loc[k, "q25_sharpe"]) for k, _, _ in rows]
    hi = [float(s25.loc[k, "q75_sharpe"] - s25.loc[k, "med_sharpe"]) for k, _, _ in rows]
    cols = [col for _, _, col in rows]

    axes[0].axvline(0.0, color=INK, ls="--", lw=1.1)
    axes[0].barh(y_pos, vals, color=cols, alpha=0.85, height=0.65)
    axes[0].errorbar(vals, y_pos, xerr=[lo, hi], fmt="none", ecolor=INK2, capsize=3, lw=1.1)
    axes[0].set(
        yticks=y_pos,
        yticklabels=[lbl for _, lbl, _ in rows],
        xlabel="Median excess Sharpe ratio across 15 assets (IQR bars, 25 bps)",
        title="(a) Economic performance vs. fixed rules & naive heuristics",
    )

    # Right: Cost sensitivity (0 -> 50 bps) for key prespecified strategies
    cost_picks = [
        ("Fixed_Fundamentalist", "Fixed CVM Fund.", "#66a61e", "-"),
        ("Naive_Momentum1m", "Naive Momentum (1m)", "#e7298a", "--"),
        ("ML_PMEnsemble_ForecastDist", "Un-gated ML (FcstDist)", BLUE, "-"),
        ("Buy_and_Hold", "Buy & Hold", INK, "-"),
        ("Naive_RandomMonkey", "Random Monkey", "#a6761d", ":"),
        ("Naive_Contrarian", "Naive Contrarian (1m)", ORANGE, "--"),
        ("Fixed_SMA10m", "Fixed SMA-10m", TEAL, "-."),
    ]
    for k, lbl, col, ls in cost_picks:
        g = bt_df[bt_df["strategy"] == k].groupby("cost_bps")["ann_return"].median() * 100.0
        axes[1].plot(g.index, g.values, marker="o", lw=2.0, color=col, ls=ls, label=lbl)
    axes[1].set(
        xlabel="One-way transaction cost (bps)",
        ylabel="Panel median annualized return (%)",
        title="(b) Transaction-cost erosion by turnover",
        xticks=[0, 10, 25, 50],
        ylim=(2.0, 20.5),
    )
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID, fontsize=7.9, loc="upper right", ncol=2)
    _save_fig(fig, "fig_v2_08_economic_backtest.png")


# ---------------------------------------------------------------------------
# TABLES
# ---------------------------------------------------------------------------

def export_all_tables(
    audit_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    size_df: pd.DataFrame,
    hz_df: pd.DataFrame,
    map_df: pd.DataFrame,
    seq_df: pd.DataFrame,
    m_cvm: pd.DataFrame,
    m_long: pd.DataFrame,
    m_week: pd.DataFrame,
    bt_df: pd.DataFrame,
):
    pct = lambda v: f"{100 * v:.1f}" + r"\%"
    pct_s = lambda v: f"{100 * v:+.1f}" + r"\%"
    f3 = lambda v: f"{v:.3f}"
    f2 = lambda v: f"{v:.2f}"
    i0 = lambda v: f"{int(round(v))}"

    # Table 1: Panel overview & volatility regimes
    t1 = audit_df.merge(vol_df.drop(columns=["cluster", "sector"], errors="ignore"), on="asset", how="left")[
        [
            "asset", "sector", "monthly_pf_rows", "monthly_long_p_rows", "weekly_p_rows",
            "train_exp_mean_sd", "eval_sd", "sd_ratio_eval_to_train",
            "exp_sideways_share", "roll36_sideways_share", "ewma_sideways_share",
        ]
    ].rename(
        columns={
            "asset": "Asset",
            "sector": "Sector",
            "monthly_pf_rows": "PF (m)",
            "monthly_long_p_rows": "Long (m)",
            "weekly_p_rows": "Weekly",
            "train_exp_mean_sd": "Train SD",
            "eval_sd": "Eval SD",
            "sd_ratio_eval_to_train": "SD Ratio",
            "exp_sideways_share": "Exp. Side.",
            "roll36_sideways_share": "Roll36 Side.",
            "ewma_sideways_share": "EWMA Side.",
        }
    )
    _write_booktabs(
        t1,
        "table_v2_1_assets_and_regimes",
        col_fmt={
            "PF (m)": i0, "Long (m)": i0, "Weekly": i0,
            "Train SD": pct, "Eval SD": pct, "SD Ratio": f2,
            "Exp. Side.": pct, "Roll36 Side.": pct, "EWMA Side.": pct,
        },
        align="llrrrrrrrrr",
    )

    # Table 2: CW & Gate empirical size audit
    t2 = size_df[
        ["model", "block", "dgp", "replications", "cw_only_size", "gate_joint_size", "gw_gate_size", "eprocess_gate_size", "median_r2_os"]
    ].rename(
        columns={
            "model": "Model",
            "block": "Block",
            "dgp": "DGP",
            "replications": "Reps",
            "cw_only_size": "CW Size",
            "gate_joint_size": "Gate Size",
            "gw_gate_size": "GW Gate",
            "eprocess_gate_size": "E-Proc Gate",
            "median_r2_os": "Med. R2_OS",
        }
    )
    _write_booktabs(
        t2,
        "table_v2_2_cw_size_audit",
        col_fmt={"Reps": i0, "CW Size": pct, "Gate Size": pct, "GW Gate": pct, "E-Proc Gate": pct, "Med. R2_OS": pct_s},
        align="lllrrrrrr",
    )

    # Table 3: Decision mapping simulation
    t3 = map_df[
        ["rho2", "mapping", "gate_approval_rate", "mean_directional_rate", "mean_macro_f1", "mean_net_sharpe_25bps", "mean_monthly_turnover"]
    ].rename(
        columns={
            "rho2": "True R2",
            "mapping": "Decision Layer",
            "gate_approval_rate": "Gate Pass",
            "mean_directional_rate": "Dir. Rate",
            "mean_macro_f1": "Macro F1",
            "mean_net_sharpe_25bps": "Net Sharpe",
            "mean_monthly_turnover": "Turnover",
        }
    )
    _write_booktabs(
        t3,
        "table_v2_3_decision_mapping_sim",
        col_fmt={"True R2": pct, "Gate Pass": pct, "Dir. Rate": pct, "Macro F1": f3, "Net Sharpe": f2, "Turnover": pct},
        align="rlrrrrr",
    )

    # Table 4: Sequential repeated promotion testing (H0 and rho2=0.05 pivoted by policy)
    seq_piv = (
        seq_df[seq_df["rho2"].isin([0.0, 0.05])]
        .pivot(index=["rho2", "schedule", "mean_looks"], columns="policy", values="ever_approved_rate")
        .reset_index()
    )
    sched_rank = {s: i for i, s in enumerate(["single_shot", "annual", "semiannual", "quarterly", "monthly", "ks_drift"])}
    seq_piv["_ord"] = seq_piv["schedule"].map(sched_rank)
    seq_piv = seq_piv.sort_values(["rho2", "_ord"]).drop(columns="_ord")
    seq_piv = seq_piv[["rho2", "schedule", "mean_looks", "naive_cw", "hysteresis_2", "obf_spending", "eprocess_anytime"]].rename(
        columns={
            "rho2": "True R2",
            "schedule": "Schedule",
            "mean_looks": "Looks",
            "naive_cw": "Naive CW",
            "hysteresis_2": "2-Step Conf.",
            "obf_spending": "OBF Spend",
            "eprocess_anytime": "E-Process",
        }
    )
    _write_booktabs(
        seq_piv,
        "table_v2_4_sequential_gate",
        col_fmt={"True R2": pct, "Looks": lambda v: f"{v:.1f}", "Naive CW": pct, "2-Step Conf.": pct, "OBF Spend": pct, "E-Process": pct},
        align="rlrrrrr",
    )

    # Table 5: Multi-asset summary across all 3 horizons
    summary_rows = []
    for asset in audit_df["asset"]:
        rc = m_cvm[(m_cvm["asset"] == asset) & (m_cvm["period"] == "retrospective")]
        rl = m_long[(m_long["asset"] == asset) & (m_long["period"] == "retrospective")]
        rw = m_week[(m_week["asset"] == asset) & (m_week["period"] == "retrospective")]
        best_c = rc.loc[rc["r2_os"].idxmax()] if len(rc) else None
        summary_rows.append(
            {
                "Asset": asset,
                "T (m)": int(rc["n"].iloc[0]) if len(rc) else np.nan,
                "Best Model (m)": f"{best_c['block']}/{best_c['model']}" if best_c is not None else "--",
                "Best R2 (m)": float(best_c["r2_os"]) if best_c is not None else np.nan,
                "Min Holm p (m)": float(rc["cw_p_holm"].min()) if len(rc) else np.nan,
                "Holm Pass (m)": int(rc["gate_holm_approved"].sum()) if len(rc) else 0,
                "Best R2 (Long)": float(rl["r2_os"].max()) if len(rl) else np.nan,
                "Holm Pass (Long)": int(rl["gate_holm_approved"].sum()) if len(rl) else 0,
                "Best R2 (Wk)": float(rw["r2_os"].max()) if len(rw) else np.nan,
                "Holm Pass (Wk)": int(rw["gate_holm_approved"].sum()) if len(rw) else 0,
            }
        )
    t5 = pd.DataFrame(summary_rows)
    _write_booktabs(
        t5,
        "table_v2_5_multiasset_summary",
        col_fmt={
            "T (m)": i0, "Best R2 (m)": pct_s, "Min Holm p (m)": f3,
            "Holm Pass (m)": i0, "Best R2 (Long)": pct_s, "Holm Pass (Long)": i0,
            "Best R2 (Wk)": pct_s, "Holm Pass (Wk)": i0,
        },
        align="lrlrrrrrrr",
    )

    # Table 6: Model-family comparison across the 15-asset monthly CVM panel
    rc_all = m_cvm[m_cvm["period"] == "retrospective"]
    t6 = (
        rc_all.groupby(["block", "model"], as_index=False)
        .agg(
            assets=("asset", "nunique"),
            med_r2=("r2_os", "median"),
            mean_r2=("r2_os", "mean"),
            pos_r2=("r2_os", lambda s: int((s > 0).sum())),
            single_pass=("gate_single_approved", "sum"),
            holm_pass=("gate_holm_approved", "sum"),
            eproc_pass=("gate_eprocess_approved", "sum"),
            med_f1_marg=("macro_f1", "median"),
            med_f1_fdist=("macro_f1_fdist", "median"),
        )
        .sort_values(["block", "med_r2"], ascending=[True, False])
        .rename(
            columns={
                "block": "Block",
                "model": "Model",
                "assets": "N",
                "med_r2": "Med. R2",
                "mean_r2": "Mean R2",
                "pos_r2": "R2>0",
                "single_pass": "CW Pass",
                "holm_pass": "Holm Pass",
                "eproc_pass": "E-Pass",
                "med_f1_marg": "F1 (Marg)",
                "med_f1_fdist": "F1 (Fcst)",
            }
        )
    )
    _write_booktabs(
        t6,
        "table_v2_6_model_comparison",
        col_fmt={
            "N": i0, "Med. R2": pct_s, "Mean R2": pct_s, "R2>0": i0,
            "CW Pass": i0, "Holm Pass": i0, "E-Pass": i0, "F1 (Marg)": f3, "F1 (Fcst)": f3,
        },
        align="llrrrrrrrrr",
    )

    # Table 7: Panel Economic Backtest Summary at 25 bps (with 0 bps & 50 bps return columns)
    bt0 = bt_df[bt_df["cost_bps"] == 0].groupby("strategy")["ann_return"].median()
    bt50 = bt_df[bt_df["cost_bps"] == 50].groupby("strategy")["ann_return"].median()
    t7 = (
        bt_df[bt_df["cost_bps"] == 25]
        .groupby(["category", "strategy"], as_index=False)
        .agg(
            ann_25=("ann_return", "median"),
            sharpe_25=("sharpe", "median"),
            mdd_25=("max_drawdown", "median"),
            cer_25=("cer_ann", "median"),
            turn=("mean_monthly_turnover", "mean"),
        )
    )
    t7["ann_0"] = t7["strategy"].map(bt0)
    t7["ann_50"] = t7["strategy"].map(bt50)
    t7 = t7.sort_values("sharpe_25", ascending=False)[
        ["category", "strategy", "ann_0", "ann_25", "ann_50", "sharpe_25", "mdd_25", "cer_25", "turn"]
    ].rename(
        columns={
            "category": "Type",
            "strategy": "Strategy",
            "ann_0": "Ann (0bp)",
            "ann_25": "Ann (25bp)",
            "ann_50": "Ann (50bp)",
            "sharpe_25": "Sharpe",
            "mdd_25": "Max DD",
            "cer_25": "CER",
            "turn": "Turnover",
        }
    )
    _write_booktabs(
        t7,
        "table_v2_7_backtest_panel",
        col_fmt={"Ann (0bp)": pct_s, "Ann (25bp)": pct_s, "Ann (50bp)": pct_s, "Sharpe": f2, "Max DD": pct, "CER": pct_s, "Turnover": pct},
        align="llrrrrrrr",
    )

    # Table 8: Dedicated VALE3 Backtest at 25 bps
    t8 = (
        bt_df[(bt_df["asset"] == "VALE3") & (bt_df["cost_bps"] == 25)]
        .sort_values("sharpe", ascending=False)[
            ["category", "strategy", "total_return", "ann_return", "sharpe", "max_drawdown", "cer_ann", "mean_monthly_turnover", "time_in_market"]
        ]
        .rename(
            columns={
                "category": "Type",
                "strategy": "Strategy",
                "total_return": "Total Ret",
                "ann_return": "Ann Ret",
                "sharpe": "Sharpe",
                "max_drawdown": "Max DD",
                "cer_ann": "CER",
                "mean_monthly_turnover": "Turnover",
                "time_in_market": "Invested",
            }
        )
    )
    _write_booktabs(
        t8,
        "table_v2_8_backtest_vale3",
        col_fmt={"Total Ret": pct_s, "Ann Ret": pct_s, "Sharpe": f2, "Max DD": pct, "CER": pct_s, "Turnover": pct, "Invested": pct},
        align="llrrrrrrr",
    )


def main():
    _setup_style()
    audit_df = pd.read_csv(V2_PROCESSED / "panel_audit.csv")
    vol_df = pd.read_csv(V2_OUTPUT / "volatility/volatility_regimes.csv").merge(
        audit_df[["asset", "cluster", "sector"]], on="asset", how="left"
    )
    size_df = pd.read_csv(V2_OUTPUT / "simulations/cw_model_size_audit.csv")
    hz_df = pd.read_csv(V2_OUTPUT / "simulations/horizon_power_curves.csv")
    map_df = pd.read_csv(V2_OUTPUT / "simulations/decision_mapping_simulation.csv")
    seq_df = pd.read_csv(V2_OUTPUT / "simulations/sequential_gate_simulation.csv")
    m_cvm = pd.read_csv(V2_OUTPUT / "monthly_cvm/metrics.csv")
    m_long = pd.read_csv(V2_OUTPUT / "monthly_long/metrics.csv")
    m_week = pd.read_csv(V2_OUTPUT / "weekly/metrics.csv")
    bt_df = pd.read_csv(V2_OUTPUT / "backtest/backtest_all_assets.csv")

    fig_architecture()
    fig_volatility_regimes(vol_df)
    fig_cw_size_audit(size_df)
    fig_horizon_power(hz_df)
    fig_decision_mapping(map_df)
    fig_sequential_gate(seq_df)
    fig_multiasset_r2os(m_cvm, m_long, m_week)
    fig_economic_backtest(bt_df)

    export_all_tables(audit_df, vol_df, size_df, hz_df, map_df, seq_df, m_cvm, m_long, m_week, bt_df)
    print("Generated 8 v2 figures (300 dpi) and 8 v2 CSV/LaTeX tables!", flush=True)


if __name__ == "__main__":
    main()

