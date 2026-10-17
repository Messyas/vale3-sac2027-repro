"""Offline source integrity, model chronology and independently frozen results."""

import hashlib

import pandas as pd
import pytest

from vale3repro import config
from vale3repro.evaluation import primary
from vale3repro.validation import comparisons, source_comparisons, snapshot_integrity


def test_snapshot_hashes_and_membership():
    rows = snapshot_integrity()
    assert len(rows) == 37
    assert all(row["passed"] for row in rows)


def test_dataset_hash():
    assert (
        hashlib.sha256(config.DATASET.read_bytes()).hexdigest()
        == config.STUDY["study"]["dataset_sha256"]
    )


def test_training_labels_known_at_decision():
    frame = pd.read_csv(
        config.REPRODUCED / "predictions.csv",
        parse_dates=["train_label_max", "decision_date"],
    )
    assert (frame.train_label_max <= frame.decision_date).all()
    assert (frame.train_n >= config.MIN_TRAIN).all()
    assert len(frame) == 360


def test_all_paper_references_have_computed_values():
    assert all(row["status"] != "not_run" for row in comparisons())


def test_independent_full_precision_references():
    failures = [
        row
        for row in source_comparisons()
        if row["status"] not in ["pass", "noncanonical_sensitivity"]
        and not row["number"].startswith("classifiers.")
    ]
    assert not failures, failures


def test_published_values_with_explicit_rounding():
    failures = [
        row
        for row in comparisons()
        if row["status"] not in ["pass", "noncanonical_sensitivity"]
        and not row["number"].startswith(
            ("exploratory.earlier.", "exploratory.permutation.")
        )
    ]
    assert not failures, failures


def test_exploratory_ridge_and_forest_equal_primary():
    keys = ["period", "block", "model", "month"]
    main = pd.read_csv(config.REPRODUCED / "predictions.csv").sort_values(keys)
    extra = pd.read_csv(config.OUTPUT / "exploratory/regressors/predictions.csv")
    extra = extra[extra.model.isin(primary.MODELS)].sort_values(keys)
    assert main[keys].reset_index(drop=True).equals(extra[keys].reset_index(drop=True))
    assert (abs(main.predicted.to_numpy() - extra.predicted.to_numpy()) < 1e-10).all()


@pytest.mark.canonical
def test_classifier_results_match_existing_artifact():
    if not config.CANONICAL:
        config.require_canonical_comparison()
        pytest.skip("Table 5 exact comparison requires canonical Linux")
    reference = pd.read_csv(
        config.ROOT / "results/expected/exploratory/classifiers.csv"
    )
    reference["scheme"] = reference.scheme.map(
        dict(
            zip(
                reference.scheme.drop_duplicates(),
                config.STUDY["exploratory"]["classifier_schemes"],
            )
        )
    )
    reference["block"] = reference.vars.map(
        {"C (13 vars)": "full", "R (peer only)": "peer"}
    )
    actual = pd.read_csv(config.OUTPUT / "exploratory/classifiers.csv")
    merged = reference.merge(
        actual, on=["protocol", "scheme", "block", "model"], validate="one_to_one"
    )
    assert len(merged) == 96
    assert (abs(merged.macroF1 - merged.macro_f1) < 1e-10).all()
    assert (abs(merged.acc - merged.accuracy) < 1e-10).all()


def test_supplementary_leakage_has_expected_effect():
    leakage = pd.read_csv(config.OUTPUT / "supplementary/leakage.csv")
    assert not bool(leakage.iloc[0].gate_approved)
    assert bool(leakage.iloc[1].gate_approved)
    assert leakage.iloc[1].cw_p_one_sided < 0.001
    assert leakage.iloc[1].r2_os > 0.5


def test_2026_check_remains_descriptive():
    metrics = pd.read_csv(config.REPRODUCED / "metrics.csv")
    check = metrics[metrics.period == "2026_check"]
    assert len(check) == 4
    assert (check.cw_p_one_sided > 0.76).all()
    assert (check.predicted_sideways == 8).all()


@pytest.mark.canonical
def test_table5_and_permutations_in_canonical_environment():
    if not config.CANONICAL:
        config.require_canonical_comparison()
        pytest.skip("Exact Table 5 and permutation references require pinned Linux")
    rows = [
        r
        for r in comparisons()
        if r["number"].startswith(("exploratory.earlier.", "exploratory.permutation."))
    ]
    assert all(r["status"] == "pass" for r in rows), rows
