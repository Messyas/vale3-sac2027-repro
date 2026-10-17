"""Reproduce additional regressors and the earlier classification pipeline."""

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from vale3repro import config
from vale3repro.evaluation import primary

OUT = config.OUTPUT / "exploratory"
FULL = [
    "vale_return_1m",
    "vale_return_3m",
    "vale_volatility_21d",
    "ibovespa_return_1m",
    "usdbrl_return_1m",
    "bhp_return_1m",
    "rio_return_1m",
    "peer_miner_return_1m",
    "iron_return_1m",
    "iron_return_3m",
    "operating_margin_ttm",
    "cash_flow_to_assets_ttm",
    "revenue_growth_yoy",
]
TARGET = "next_month_return"


def regressors():
    settings = config.STUDY["exploratory"]
    return {
        **primary.MODELS,
        "OLS": LinearRegression,
        "kNN": lambda: make_pipeline(
            StandardScaler(), KNeighborsRegressor(settings["neighbors"])
        ),
        "Tree": lambda: DecisionTreeRegressor(random_state=config.FOREST_SEED),
        "SVR": lambda: make_pipeline(StandardScaler(), SVR()),
        "MLP": lambda: make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=tuple(settings["mlp_hidden"]),
                max_iter=settings["max_iter"],
                random_state=config.FOREST_SEED,
            ),
        ),
    }


def classifiers():
    settings = config.STUDY["exploratory"]
    return {
        "kNN": lambda: KNeighborsClassifier(settings["neighbors"]),
        "NB": GaussianNB,
        "DT": lambda: DecisionTreeClassifier(random_state=config.FOREST_SEED),
        "RF": lambda: RandomForestClassifier(
            config.STUDY["models"]["forest_trees"], random_state=config.FOREST_SEED
        ),
        "LR": lambda: LogisticRegression(max_iter=settings["max_iter"]),
        "SVC": SVC,
        "NN": lambda: MLPClassifier(
            tuple(settings["mlp_hidden"]),
            max_iter=settings["max_iter"],
            random_state=config.FOREST_SEED,
        ),
    }


def additional_regressors():
    folder = OUT / "regressors"
    metrics = primary.main(models=regressors(), output=folder)
    predictions = pd.read_csv(folder / "predictions.csv", parse_dates=["month"])
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    length = config.STUDY["inference"]["block_lengths"][0]
    draws = config.STUDY["inference"]["bootstrap_resamples"]
    lows, highs = [], []
    for row in metrics.itertuples():
        group = predictions[
            (predictions.period == row.period)
            & (predictions.block == row.block)
            & (predictions.model == row.model)
        ].sort_values("month")
        if row.period != "retrospective":
            lows.append(np.nan)
            highs.append(np.nan)
            continue
        eb = (group.actual - group.baseline).to_numpy() ** 2
        em = (group.actual - group.predicted).to_numpy() ** 2
        n = len(group)
        starts = rng.integers(0, n, size=(draws, int(np.ceil(n / length))))
        indices = ((starts[:, :, None] + np.arange(length)) % n).reshape(draws, -1)[
            :, :n
        ]
        low, high = np.quantile(
            1 - em[indices].sum(1) / eb[indices].sum(1), [0.025, 0.975]
        )
        lows.append(float(low))
        highs.append(float(high))
    metrics["ci_low"], metrics["ci_high"] = lows, highs
    metrics.to_csv(folder / "metrics.csv", index=False)
    print("Additional regressors completed", flush=True)
    return metrics


def discretize(frame, reference, features, cuts):
    fields = features + [TARGET]
    mean, sd = reference[fields].mean(), reference[fields].std(ddof=1)
    if sd.le(0).any():
        raise ValueError("Constant discretized variable")
    x = np.column_stack(
        [np.digitize((frame[f] - mean[f]) / sd[f], cuts) for f in features]
    )
    y = np.digitize((frame[TARGET] - mean[TARGET]) / sd[TARGET], cuts)
    return x, y


def classify_group(data, protocol, scheme, features):
    cuts = config.STUDY["exploratory"]["classifier_schemes"][scheme]
    first = config.STUDY["exploratory"]["first_test_month"]
    last = config.STUDY["study"]["retrospect_through"]
    test = data[data.month.dt.to_period("M").between(pd.Period(first), pd.Period(last))]
    factories = classifiers()
    predictions = {name: [] for name in ["Majority", *factories]}
    actual, audits = [], []
    fitted = None
    for index, row in test.iterrows():
        train = (
            data[
                (data.decision_date < row.decision_date)
                & (data.label_available_at <= row.decision_date)
            ]
            if protocol == "point-in-time"
            else data[data.month < first + "-01"]
        )
        reference = train if protocol == "point-in-time" else data
        x_train, y_train = discretize(train, reference, features, cuts)
        x_test, y_test = discretize(data.loc[[index]], reference, features, cuts)
        actual.append(int(y_test[0]))
        predictions["Majority"].append(int(np.bincount(y_train).argmax()))
        if fitted is None or protocol == "point-in-time":
            fitted = {
                name: factory().fit(x_train, y_train)
                for name, factory in factories.items()
            }
        for name, model in fitted.items():
            predictions[name].append(int(model.predict(x_test)[0]))
        audits.append(
            {
                "month": row.month,
                "decision_date": row.decision_date,
                "train_label_max": train.label_available_at.max(),
                "train_n": len(train),
            }
        )
    return (
        np.asarray(actual),
        {k: np.asarray(v) for k, v in predictions.items()},
        audits,
        len(cuts) + 1,
    )


def vector_macro_f1(labels, predicted, classes):
    """Return macro F1 for each row of a batch of label permutations."""
    labels = np.atleast_2d(labels)
    score = np.zeros(labels.shape[0])
    for k in range(classes):
        true_positive = ((labels == k) & (predicted == k)).sum(axis=1)
        denominator = (labels == k).sum(axis=1) + (predicted == k).sum()
        score += np.divide(
            2 * true_positive,
            denominator,
            out=np.zeros_like(score),
            where=denominator > 0,
        )
    return score / classes


def earlier_pipeline():
    data = pd.read_csv(
        config.DATASET, parse_dates=["month", "decision_date", "label_available_at"]
    )
    data = data.dropna(subset=FULL + [TARGET]).reset_index(drop=True)
    rows, prediction_rows, groups = [], [], []
    for protocol in ["original", "point-in-time"]:
        for scheme in config.STUDY["exploratory"]["classifier_schemes"]:
            for block, features in [("full", FULL), ("peer", ["peer_miner_return_1m"])]:
                actual, predicted, audits, classes = classify_group(
                    data, protocol, scheme, features
                )
                groups.append((protocol, scheme, block, actual, predicted, classes))
                for model, values in predicted.items():
                    rows.append(
                        dict(
                            protocol=protocol,
                            scheme=scheme,
                            block=block,
                            model=model,
                            n=len(actual),
                            accuracy=accuracy_score(actual, values),
                            macro_f1=f1_score(
                                actual,
                                values,
                                labels=range(classes),
                                average="macro",
                                zero_division=0,
                            ),
                        )
                    )
                    for audit, y, p in zip(audits, actual, values):
                        prediction_rows.append(
                            dict(
                                **audit,
                                protocol=protocol,
                                scheme=scheme,
                                block=block,
                                model=model,
                                actual_class=int(y),
                                predicted_class=int(p),
                            )
                        )
                print(f"Earlier pipeline: {protocol}, {scheme}, {block}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "classifiers.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        OUT / "classifier_predictions.csv", index=False
    )
    summary = []
    for (protocol, scheme, block), group in frame.groupby(
        ["protocol", "scheme", "block"], sort=False
    ):
        candidates = group[group.model != "Majority"]
        best = candidates.loc[candidates.macro_f1.idxmax()]
        summary.append(
            dict(
                protocol=protocol,
                scheme=scheme,
                block=block,
                majority_f1=float(
                    group.loc[group.model == "Majority", "macro_f1"].iloc[0]
                ),
                median_f1=float(candidates.macro_f1.median()),
                best_f1=float(best.macro_f1),
                best_model=best.model,
            )
        )
    pd.DataFrame(summary).to_csv(OUT / "earlier_summary.csv", index=False)
    rng = np.random.default_rng(config.STUDY["inference"]["permutation_seed"])
    count = config.STUDY["inference"]["permutations"]
    permutations = []
    for protocol in ["original", "point-in-time"]:
        selected = [group for group in groups if group[0] == protocol]
        n = len(selected[0][3])
        indices = np.array([rng.permutation(n) for _ in range(count)])
        maxima = np.zeros(count)
        observed = []
        for _, scheme, block, actual, predicted, classes in selected:
            labels = actual[indices]
            for model, values in predicted.items():
                if model == "Majority":
                    continue
                maxima = np.maximum(maxima, vector_macro_f1(labels, values, classes))
                observed.append(float(vector_macro_f1(actual, values, classes)[0]))
        best = max(observed)
        permutations.append(
            dict(
                protocol=protocol,
                combinations=len(observed),
                resamples=count,
                observed_max=best,
                p=float(np.mean(maxima >= best)),
                null_max95=float(np.quantile(maxima, 0.95)),
            )
        )
        pd.DataFrame({"maximum_macro_f1": maxima}).to_csv(
            OUT / f"permutation_{protocol}.csv", index=False
        )
    pd.DataFrame(permutations).to_csv(OUT / "permutation.csv", index=False)
    return frame


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        additional_regressors()
        earlier_pipeline()
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "canonical": config.CANONICAL,
                "environment": config.ENVIRONMENT,
                "convergence_warnings": sum(
                    isinstance(w.message, ConvergenceWarning) for w in caught
                ),
                "regressor_bootstrap_order": "sorted period, block, model; skip 2026; consecutive RNG stream",
                "permutation_order": "original then point-in-time; joint month permutations across 42 candidates",
                "original_fit_cache": "identical fixed training data fitted once per scheme/block/model",
                "seed": config.STUDY["inference"]["permutation_seed"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
