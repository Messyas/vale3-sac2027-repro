# Fixed evaluation protocol

This document restates the supplied fixed protocol. It does not constitute a new preregistration.

The common complete-case sample has 162 monthly decisions from March 2013 through August 2026. Each expanding training window contains only earlier decisions whose target is already public at the current decision. At least 72 training months are required. Retrospective decisions span March 2019 through December 2025 (82); January through August 2026 supply eight chronological checks. The benchmark is the training-window historical target mean.

P contains the peer-miner monthly return. PF adds operating margin TTM, operating cash flow over assets TTM, and annual revenue growth. StandardScaler plus Ridge uses alpha 1. Forest uses 300 trees, depth 4, minimum leaf 5 and seed 0. The configuration is stored in `config/study.yaml`.

Classes use training mean plus/minus 0.6745 sample standard deviations for both observations and forecasts. Primary continuous scores are MAE, RMSE and Campbell-Thompson out-of-sample R-squared. Clark-West uses the adjusted squared-loss difference, Bartlett/Newey-West variance at three lags and a one-sided Student t tail with T-1 degrees of freedom. Holm adjustment applies to the four retrospective configurations. The gate requires positive out-of-sample R-squared and unadjusted Clark-West p below 0.05 for its single candidate.

Supplementary work uses circular paired-error bootstrap blocks of six months, 10,000 draws, seed 2027; an intentional target-month peer leakage control; and 500 closed-form Ridge simulations per strength. Exploratory work uses the five specified additional regressors and the earlier seven-classifier pipeline, with 2,000 joint test-label permutations and seed 2027.

## Canonical environment and reference corrections

Exact reproduction is defined on Linux with Python 3.12, NumPy 2.3.4, pandas 2.3.3, SciPy 1.18.1 and scikit-learn 1.7.2. The Docker recipe uses `python:3.12-slim`; Ubuntu under WSL is the validated environment. Native Windows Table 5 outputs are sensitivity results. Default kNN neighbor ties are left unchanged. Exact Table 5 tests are marked `canonical`, warn and skip outside the canonical environment.

The former exploratory reference was generated with scikit-learn 1.9.1, NumPy 2.5.3 and pandas 3.0.5. It was replaced, with author confirmation, by an independent execution of the original regressor implementation in the pinned environment. Source, dataset and environment hashes are retained in `results/expected/exploratory/pinned_reference_provenance.json`. No statistical protocol or hyperparameter was changed.

The corrected concentration diagnostics use the same complete-case training rows as the primary evaluation, not every row with a known target. The two-sided outside-band probability is `mean(2 * normal_sf(half_width / forecast_deviation_sd))`. Corrected publication values and direct F1/R-squared rounding are recorded in the reference revision log.

Publication literals use explicit half-display-unit rounding intervals; independently frozen full-precision metrics retain absolute tolerance 0.0001, with 1e-10 for primary and classifier references. Counts require equality. No `known_reporting_error` exceptions remain.

## Deterministic draw order

Primary bootstrap: P/Ridge, P/Forest, PF/Ridge, PF/Forest; within each, block lengths 6 then 12; one consecutive RNG stream from seed 2027. Each uses 10,000 circular paired-error resamples.

Exploratory bootstrap: sorted period, block, model; skip 2026 without consuming draws; one consecutive RNG stream from seed 2027, blocks of six and 10,000 draws. Original and point-in-time classifiers use scheme order one-sigma, quartile, five-class; each uses full then peer-only inputs, with model order kNN, NB, DT, RF, LR, SVC, NN. The original protocol refits identical training data once per configuration as a computation cache.

Permutation testing uses original then point-in-time, consuming one RNG stream from seed 2027. Each of 2,000 joint month permutations is shared across the 42 candidates within its protocol. Macro F1 is vectorized with the same class averaging as sklearn. Observed maxima and null maxima are calculated without tuning or a new tie policy.

## Distribution interpretation

The distribution sample is the 176 `next_month_return` values. The price-series figure and same-month correlation use `vale_return_1m`; their alignment differs by construction. The Student reference has the fitted approximately 6.03 degrees of freedom and unit variance, so its central mass is measured within plus/minus 0.6745 of its own standard deviation. The alternative mass at empirical location/scale cutoffs is retained only as a validation note.
