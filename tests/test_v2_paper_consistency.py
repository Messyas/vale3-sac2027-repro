"""Verify that every figure, citation, and key numerical claim in the revised LaTeX manuscript matches v2 CSV outputs."""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd

from vale3repro.v2 import ROOT, V2_OUTPUT

TEX_PATH = ROOT / "acoes-artigo/ACM SAC template.tex"
PAPER_DIR = ROOT / "acoes-artigo"


def test_all_referenced_figures_exist_at_300dpi():
    from PIL import Image

    tex = TEX_PATH.read_text(encoding="utf-8")
    assert r"\begin{tikzpicture}" in tex, "Expected native TikZ pipeline figure"
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    assert len(figs) == 7, f"Expected 7 v2 raster figures, found {len(figs)}: {figs}"
    for fname in figs:
        p = PAPER_DIR / fname
        assert p.is_file(), f"Missing figure in acoes-artigo/: {fname}"
        with Image.open(p) as im:
            dpi = im.info.get("dpi", (0, 0))
            assert all(299.0 <= d <= 301.0 for d in dpi), f"{fname} DPI={dpi}"


def test_no_legacy_or_internal_framing_in_manuscript():
    tex = TEX_PATH.read_text(encoding="utf-8")
    assert "When Should a Financial Forecasting Model Be Promoted?" in tex
    body = tex.split(r"\end{filecontents*}", 1)[1]
    body_clean = re.sub(r"fig_v2_\S+|references-v2", "", body)
    forbidden = [
        (r"governance", "governance"),
        (r"decision-support bot", "decision-support bot"),
        (r"\bbots?\b", "bot/bots"),
        (r"fixed rule", "fixed rule"),
        (r"mlops", "MLOps"),
        (r"mlflow", "MLflow"),
        (r"\bv1\b", "v1"),
        (r"\bv2\b", "v2"),
    ]
    for pattern, label in forbidden:
        matches = re.findall(pattern, body_clean, flags=re.IGNORECASE)
        assert not matches, f"Found forbidden legacy/internal term {label!r}: {matches}"


def test_all_citations_defined_in_embedded_bib():
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", tex))
    cited = set()
    for grp in re.findall(r"\\cite[a-z]*\{([^}]+)\}", tex):
        for k in grp.split(","):
            cited.add(k.strip())
    missing = cited - bib_keys
    assert not missing, f"Undefined citation keys: {sorted(missing)}"


def test_all_refs_have_matching_labels():
    tex = TEX_PATH.read_text(encoding="utf-8")
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    missing = refs - labels
    assert not missing, f"Undefined label references: {sorted(missing)}"


def test_clark_west_eq7_is_expanded_with_plus_sign():
    tex = TEX_PATH.read_text(encoding="utf-8")
    assert "+ (\\hat{y}_t - \\bar{y}_t)^2 = 2(y_t - \\bar{y}_t)(\\hat{y}_t - \\bar{y}_t)" in tex


def test_headline_numbers_match_v2_csv_outputs():
    tex = TEX_PATH.read_text(encoding="utf-8")
    m_cvm = pd.read_csv(V2_OUTPUT / "monthly_cvm/metrics.csv")
    m_long = pd.read_csv(V2_OUTPUT / "monthly_long/metrics.csv")
    m_week = pd.read_csv(V2_OUTPUT / "weekly/metrics.csv")

    r_cvm = m_cvm[m_cvm["period"] == "retrospective"]
    r_long = m_long[m_long["period"] == "retrospective"]
    r_week = m_week[m_week["period"] == "retrospective"]
    total_cfgs = len(r_cvm) + len(r_long) + len(r_week)
    assert total_cfgs == 711
    assert "711" in tex

    # Verify ITUB4 per-asset Holm approval + 2026 failure
    itub = r_cvm[(r_cvm["asset"] == "ITUB4") & (r_cvm["block"] == "P") & (r_cvm["model"] == "GradBoost")].iloc[0]
    assert abs(itub["r2_os"] - 0.1219) < 0.001
    assert "+12.2\\%" in tex
    assert "0.020" in tex

    # Verify sequential gate headline inflation (2.8% -> 14.4% monthly)
    seq = pd.read_csv(V2_OUTPUT / "simulations/sequential_gate_simulation.csv")
    h0 = seq[seq["rho2"] == 0.0]
    single = float(h0[(h0["schedule"] == "single_shot") & (h0["policy"] == "naive_cw")]["ever_approved_rate"].iloc[0])
    monthly = float(h0[(h0["schedule"] == "monthly") & (h0["policy"] == "naive_cw")]["ever_approved_rate"].iloc[0])
    assert abs(single - 0.0275) < 1e-4
    assert abs(monthly - 0.144) < 1e-4
    assert "14.4\\%" in tex

    # Verify horizon power low-power claim (12.4% at T=82, R2=1%; 82.2% at T=1000)
    hz = pd.read_csv(V2_OUTPUT / "simulations/horizon_power_curves.csv")
    p82 = float(hz[(hz["eval_T"] == 82) & (hz["rho2"] == 0.01)]["power_single_cw"].iloc[0])
    p1000 = float(hz[(hz["eval_T"] == 1000) & (hz["rho2"] == 0.01)]["power_single_cw"].iloc[0])
    assert abs(p82 - 0.124) < 1e-4
    assert abs(p1000 - 0.822) < 1e-4
    assert "12.4\\%" in tex
    assert "82.2\\%" in tex

