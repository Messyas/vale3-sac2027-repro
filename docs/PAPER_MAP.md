# Paper-to-code map

| Paper content | Function | Generated evidence |
|---|---|---|
| Data sources and decision rows | `dataset/build.py:main`, `dataset/prices.py:prices` | `data/processed/dataset.csv` |
| Consolidated accounting and versions | `dataset/build.py:filings`, `dataset/accounting.py:fundamentals` | `filings.csv`, `accounting_availability.csv` |
| Table 1 | `tables.py:variables` | `results/output/tables/table1.csv`, `.tex` |
| Table 2 and Gaussian probabilities | `analysis/distribution.py:main`, `tables.py:schemes` | `distribution/schemes.csv`, `table2.csv`, `.tex` |
| Discretization and normality numbers | `analysis/distribution.py:calculate` | `distribution/numbers.json` |
| Training windows and Table 3 | `evaluation/primary.py:main`, `evaluation/protocol.py:score` | `primary/metrics.csv`, `predictions.csv`, `table3.csv`, `.tex` |
| Bootstrap intervals | `evaluation/supplementary.py:bootstrap` | `supplementary/r2os_bootstrap.csv` |
| Sideways concentration | `analysis/diagnostics.py:main` | `diagnostics/concentration.csv`, `bands.csv` |
| Gate and no-signal behavior | `gate.py:evaluate`, `gate.py:decision` | `diagnostics/gate.json`, gate tests |
| Leakage experiment | `evaluation/supplementary.py:leakage` | `supplementary/leakage.csv`, forecasts |
| Gate operating characteristic | `evaluation/supplementary.py:operating_characteristic` | Simulation summaries, raw 3,500 replications |
| Table 4 | `evaluation/exploratory.py:additional_regressors`, `tables.py:additional_table` | Regressor metrics, forecasts, `table4.csv`, `.tex` |
| Table 5 | `evaluation/exploratory.py:earlier_pipeline`, `tables.py:earlier_table` | 96 classifier rows, summaries, `table5.csv`, `.tex` |
| Maximum-over-42 permutation tests | `evaluation/exploratory.py:vector_macro_f1`, `earlier_pipeline` | `exploratory/permutation.csv`, null maxima |
| Architecture | `figures.py:architecture` | `fig01_architecture_column.png` |
| Gaussian/empirical discretization | `figures.py:discretization` | `fig02_discretization_wide.png` |
| Price index and returns | `figures.py:series` | `fig03_vale3_series.png` |
| Three correlations | `figures.py:correlations` | `fig04_correlations.png` |
| Forecast and sideways band | `figures.py:forecast_bands` | `fig07_forecast_bands.png` |
| Legitimate versus leaked R-squared | `figures.py:leakage` | `fig08_leakage.png` |
| Approval curve and Wilson intervals | `figures.py:gate_power` | `fig09_gate_power.png` |
| Every numeric reference | `validation.py:all_numbers`, `comparisons` | `comparison.csv`, plus the per-number map below |

The cumulative-error figure and its descriptive paragraph were removed from the revised manuscript; no cumulative-error figure is generated. The retained seven artifact filenames remain stable and do not imply consecutive manuscript numbering. The Palhares (2025) bibliography item has no URL in the revised manuscript, as confirmed by the author; no such URL is introduced here.

The locally available PDF predates the author-confirmed corrections. The corrected reference values and revision provenance are documented separately; the old PDF is not bundled.

[Each reference number mapped to its producing file and function](validation/paper_number_map.csv). All output paths above are relative to `results/output/`, except figure filenames, which are under `figures/`.
