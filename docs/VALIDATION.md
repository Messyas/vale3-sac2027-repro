# Final canonical validation report

## Outcome

The corrected study reproduces in the canonical pinned Linux environment. There are **no remaining relevant numerical discrepancies**.

| Comparison family | Passed | Failed | Missing |
|---|---:|---:|---:|
| Corrected publication references | 245 | 0 | 0 |
| Independent full-precision references | 537 | 0 | 0 |

The publication set includes the original 199 scalar references, 20 additional-regressor confidence limits and 26 Gaussian class probabilities. Counts require exact equality. Published rounded values use explicitly recorded half-display-unit intervals. Independent full-precision comparisons use absolute tolerance 0.0001, or 1e-10 for primary and classifier metrics. No known-error exceptions remain.

All 37 immutable raw files match the original manifest. The independently rebuilt dataset has SHA-256:

`ef088f8ff8c1556f1ab3b2c0f2832f87846ebe501e68e68f30950cff8e83ccf1`

## Complete execution

Canonical platform: Ubuntu under WSL, Python 3.12.15, NumPy 2.3.4, pandas 2.3.3, SciPy 1.18.1, scikit-learn 1.7.2 and Matplotlib 3.10.7. The measured CPU is an AMD Ryzen 5 5600, six cores. The full resolved dependency set is pinned in `requirements-lock.txt`.

`make all` exited **0** after **285.44 seconds wall time (4 minutes 45 seconds)**. The internal pipeline timer recorded 284.21 seconds. This fresh execution rebuilt the snapshot data, refit every model, repeated the supplementary simulations and 2,000 permutations, and regenerated all five tables and seven figures. It is below the 900-second limit and does not call live collection.

```text
Exported Tables 1-5 as CSV and LaTeX
Rendered seven retained paper figures at 300 dpi
Publication comparisons: 245 pass; 0 fail
Offline pipeline completed in 284.21 seconds
```

[Complete make output](validation/make-all-linux.log). [Wall-time record](validation/benchmark-linux.json). [Pipeline timer](validation/runtime.json).

`python -m pytest -q` in the canonical Linux environment:

```text
22 passed, 1 deselected in 5.99s
```

The latest exact duration is recorded in the [pytest log](validation/pytest-linux.log); the network-marked test is deselected by default. Tests cover raw membership and hashes, dataset hash, training-label chronology, independent metrics, publication values, Ridge/Forest equivalence across modules, all classifier references, gate behavior on noise and strong signal, unknown-label protection, vectorized F1, retry/error provenance, deterministic CVM extraction, live-diff accounting, table exports and 300-dpi figure metadata.

Native Windows validation returns 20 passed, 2 skipped and 1 deselected, with the two requested canonical-only warnings. Table 5 comparisons warn and skip outside pinned Linux. [Windows log](validation/pytest-windows.log). Ruff passes. [Ruff log](validation/ruff.log).

The Docker recipe uses `python:3.12-slim` and the pinned lock file. Its recipe is supplied; the measured validation used WSL and is not presented as a Docker execution.

## Resolved discrepancies and evidence

| Finding | Classification | Resolution and evidence |
|---|---|---|
| Earlier PF/Tree and small PF/Forest differences | Old reference generated in a different environment | Author identified scikit-learn 1.9.1, NumPy 2.5.3 and pandas 3.0.5. Independent original-code execution in the pinned environment produces PF/Tree R-squared -1.142679630499086, CI [-1.9993, -0.4808], CW p 0.2976069498, F1 0.4135391652 and 52 sideways forecasts. [Reference provenance](../results/expected/exploratory/pinned_reference_provenance.json) |
| Default kNN tie behavior | Platform dependence | Keep default classifier unchanged; define pinned Linux as canonical. Its permutation p-values are exactly 0.0615 and 0.527. No tie policy was added. [Recorded tie evidence](validation/investigation/knn_ties.json) |
| Published forecast concentration | Implementation error in the old published descriptive calculation | Use eligible complete-case training rows. Mean half-width 0.075958765940316; expected outside counts P/Ridge 0.0, PF/Forest 0.05922849, P/Forest 2.50429048 and PF/Ridge 2.87302595. Observed counts 0, 0, 1 and 6 |
| PF/Ridge and PF/OLS F1 | Corrected publication rounding | Direct rounding to 0.291; no special comparison status remains |
| PF/OLS R-squared | Corrected publication rounding, explicitly confirmed | -22.5484437% is displayed as -22.5% |
| Student central mass | Clarified definition | The fitted approximately 6.03-df Student reference places 0.559267 within plus/minus 0.6745 of its own standard deviation |
| Locally supplied PDF | Superseded manuscript version | Its SHA-256 is `3b50359c32ad5fd78776d4b747eeaf1c5baa553a6063972a4ea82595db5530dc`; it contains old values and an old printed expression. The author confirmed the corrected two-tail formula and updated manuscript values. The old PDF was not edited or bundled |

Only as an alternative-definition note: integrating the fitted Student location/scale distribution at the empirical cutoffs yields 0.554369. This is not the corrected manuscript's central-mass definition and is not treated as a failed comparison.

The cumulative-error figure and its paragraph were removed and are not generated. The Palhares (2025) reference has no URL in the revised paper map. The primary protocol, hyperparameters, seeds and eligible training windows were preserved. [Correction history](validation/reference_revisions/author_corrections.json).

## Windows sensitivity

Native Windows changes default kNN predictions at exact-distance ties. Under the original/quartile/full protocol, median macro F1 is 0.397619 versus canonical 0.372696; under point-in-time/quartile/full it is 0.313683 versus canonical 0.290720. The Windows point-in-time permutation p-value is 0.556, compared with canonical 0.527. The original Windows permutation p is 0.0625, compared with canonical 0.0615. The conclusion of no statistically supported predictive advantage is unchanged.

[Windows classifier summaries](validation/sensitivity_windows/earlier_summary.csv). [Windows permutations](validation/sensitivity_windows/permutation.csv). These files are sensitivity evidence, not canonical references.

## Live reconstruction

`python run.py rebuild-live` completed with all 37 downloads: five Yahoo histories, one FRED series and 31 CVM archives. Every source records URL, UTC retrieval time, bytes and SHA-256. Full CVM ZIPs were temporary; only reduced extracts remain. Explicit ZIP creator-system metadata makes the extractor portable; all 31 current company extracts are byte-identical to their frozen counterparts after canonical metadata normalization.

The live dataset differs in 168 rows. Adjusted price changes are below approximately 0.000001 in the derived return columns; missing early rolling/lagged values also reflect the shorter requested collection horizon. Fundamentals and eligibility remain consistent. Current-source data need not match the frozen digest; live metrics are regenerated separately. The largest changes and the complete current Table 3 are in [the live difference report](validation/live_DIFF.md). [Download manifest](validation/live_manifest.json). [Machine-readable live summary](validation/live_summary.json).

## Figures and tables

The five CSV tables and five booktabs LaTeX fragments are under `results/output/tables/`. Seven PNGs are under `figures/`, with white backgrounds, DejaVu Sans and 300-dpi metadata. They were visually inspected against the supplied references; numeric curves and interpretations use the corrected study. Pixel identity is not required. Generated outputs are ignored by Git and reproducible from the snapshot.

## Repository tree

```text
vale3-sac2027-repro/
  README.md, LICENSE, Makefile, Dockerfile, .dockerignore
  requirements.txt, requirements-lock.txt, pyproject.toml, run.py
  config/study.yaml
  src/vale3repro/
    config.py, validation.py, gate.py, tables.py, figures.py
    collect/{sources.py,yahoo.py,fred.py,cvm.py,live.py,extract_cvm.py}
    dataset/{accounting.py,prices.py,build.py}
    evaluation/{protocol.py,primary.py,supplementary.py,exploratory.py}
    analysis/{distribution.py,diagnostics.py}
  data/{MANIFEST.json,snapshot/,processed/}
  results/expected/{paper_numbers.json,PROVENANCE.json,exploratory/,supplementary/,figures/}
  results/output/                 # ignored generated outputs, including live/
  figures/                        # ignored generated figures
  tests/{conftest.py,test_reproduction.py,test_gate.py,test_data_and_exports.py}
  docs/{DATA.md,PROTOCOL.md,PAPER_MAP.md,PAPER_ISSUES.md,VALIDATION.md,validation/}
```

## Anonymity and size

The final staged files, generated text, decompressed CVM members and image metadata are scanned for the specified identity terms and personal address/path patterns. Git contains one anonymous initial commit and no remote. The explicitly requested anonymous Git identity is confined to Git metadata. [Scan evidence](validation/anonymity.json).

The versioned payload excludes the external Python environments, ignored generated outputs and Git storage; it remains below 10 MB. These measures are kept separate so a working directory containing live data is not confused with the reviewer source artifact.

## Every publication reference

All 245 rows below pass. Difference means obtained minus corrected published reference. [Independent full-precision comparisons](validation/source_comparison.csv). [Publication CSV](validation/comparison.csv). [Each number's producing file and function](validation/paper_number_map.csv).

| Number | Expected | Obtained | Difference | Publication tolerance | Status |
|---|---:|---:|---:|---:|---|
| distribution.n | 176 | 176 | 0 | 0 | pass |
| distribution.mean | 0.0127 | 0.0127040206281636 | 4.02062816360314e-06 | 5e-05 | pass |
| distribution.std | 0.1006 | 0.100589567840311 | -1.04321596887391e-05 | 5e-05 | pass |
| distribution.autocorrelation_lag1 | 0.04 | 0.0374462314953174 | -0.00255376850468257 | 0.005 | pass |
| distribution.skew | 0.48 | 0.480204490369833 | 0.000204490369832944 | 0.005 | pass |
| distribution.excess_kurtosis | 0.94 | 0.937062036812365 | -0.00293796318763473 | 0.005 | pass |
| distribution.jarque_bera | 13.2 | 13.2034515882158 | 0.00345158821584413 | 0.05 | pass |
| distribution.jarque_bera_p | 0.0014 | 0.00135802234707568 | -4.19776529243208e-05 | 5e-05 | pass |
| distribution.shapiro_w | 0.971 | 0.970653436553076 | -0.000346563446923631 | 0.0005 | pass |
| distribution.shapiro_p | 0.0009 | 0.000898593500716374 | -1.40649928362575e-06 | 5e-05 | pass |
| distribution.down_share | 0.25 | 0.25 | 0 | 0.0005 | pass |
| distribution.sideways_share | 0.545 | 0.545454545454545 | 0.000454545454545374 | 0.0005 | pass |
| distribution.up_share | 0.205 | 0.204545454545455 | -0.00045454545454543 | 0.0005 | pass |
| distribution.sideways_n | 96 | 96 | 0 | 0 | pass |
| distribution.central_binomial_p | 0.26 | 0.258133761283964 | -0.00186623871603575 | 0.005 | pass |
| distribution.student_df | 6 | 6.02899570807532 | 0.0289957080753158 | 0.05 | pass |
| distribution.student_central_mass | 0.559 | 0.559267263010349 | 0.000267263010348961 | 0.0005 | pass |
| distribution.gaussian_cut_variance | 1.23 | 1.22746821155979 | -0.00253178844021362 | 0.005 | pass |
| distribution.empirical_cut_variance | 1.86 | 1.85676746911027 | -0.00323253088973119 | 0.005 | pass |
| distribution.variance_increase | 0.51 | 0.512680696431894 | 0.00268069643189395 | 0.005 | pass |
| distribution.gaussian_se_n72 | 0.13 | 0.130568639439174 | 0.00056863943917404 | 0.005 | pass |
| distribution.empirical_se_n72 | 0.16 | 0.160587786182437 | 0.000587786182436545 | 0.005 | pass |
| distribution.phi1 | 0.8413 | 0.841344746068543 | 4.4746068542878e-05 | 5e-05 | pass |
| distribution.phi2 | 0.97725 | 0.977249868051821 | -1.31948179160624e-07 | 5e-06 | pass |
| distribution.z75 | 0.6745 | 0.674489750196082 | -1.0249803918283e-05 | 5e-05 | pass |
| distribution.z95 | 1.6449 | 1.64485362695147 | -4.63730485278369e-05 | 5e-05 | pass |
| distribution.peer_same_month_corr | 0.743 | 0.742748373387953 | -0.000251626612047029 | 0.0005 | pass |
| distribution.peer_next_month_corr | -0.01 | -0.010056379386159 | -5.63793861589647e-05 | 0.0005 | pass |
| distribution.iron_next_month_corr | -0.113 | -0.112999022332974 | 9.77667025864326e-07 | 0.0005 | pass |
| distribution.corr95_band | 0.148 | 0.147740558843104 | -0.000259441156895829 | 0.0005 | pass |
| primary.retrospective.P.Ridge.mae | 0.0657 | 0.0657378012984242 | 3.7801298424206e-05 | 5e-05 | pass |
| primary.retrospective.P.Ridge.rmse | 0.0852 | 0.0851862645682935 | -1.37354317065047e-05 | 5e-05 | pass |
| primary.retrospective.P.Ridge.r2_os | -0.019 | -0.0194456229020814 | -0.000445622902081399 | 0.0005 | pass |
| primary.retrospective.P.Ridge.cw_p_one_sided | 0.972 | 0.97156302157455 | -0.000436978425450429 | 0.0005 | pass |
| primary.retrospective.P.Ridge.macro_f1 | 0.265 | 0.264705882352941 | -0.000294117647058834 | 0.0005 | pass |
| primary.retrospective.P.Ridge.predicted_sideways | 82 | 82 | 0 | 0 | pass |
| primary.retrospective.P.Ridge.ci_low | -0.041 | -0.0405036285688072 | 0.000496371431192799 | 0.0005 | pass |
| primary.retrospective.P.Ridge.ci_high | -0.004 | -0.0040302625083372 | -3.02625083372001e-05 | 0.0005 | pass |
| primary.retrospective.P.Ridge.n | 82 | 82 | 0 | 0 | pass |
| primary.retrospective.P.Ridge.cw_p_holm | 1 | 1 | 0 | 0.0005 | pass |
| primary.retrospective.P.Forest.mae | 0.067 | 0.0669928694782324 | -7.13052176760931e-06 | 5e-05 | pass |
| primary.retrospective.P.Forest.rmse | 0.0932 | 0.0931998403636208 | -1.59636379198913e-07 | 5e-05 | pass |
| primary.retrospective.P.Forest.r2_os | -0.22 | -0.220268085217887 | -0.000268085217887098 | 0.0005 | pass |
| primary.retrospective.P.Forest.cw_p_one_sided | 0.662 | 0.66209768187551 | 9.76818755101805e-05 | 0.0005 | pass |
| primary.retrospective.P.Forest.macro_f1 | 0.267 | 0.266666666666667 | -0.000333333333333408 | 0.0005 | pass |
| primary.retrospective.P.Forest.predicted_sideways | 81 | 81 | 0 | 0 | pass |
| primary.retrospective.P.Forest.ci_low | -0.381 | -0.381286246301964 | -0.000286246301963777 | 0.0005 | pass |
| primary.retrospective.P.Forest.ci_high | -0.019 | -0.0194378808502346 | -0.0004378808502346 | 0.0005 | pass |
| primary.retrospective.P.Forest.n | 82 | 82 | 0 | 0 | pass |
| primary.retrospective.P.Forest.cw_p_holm | 1 | 1 | 0 | 0.0005 | pass |
| primary.retrospective.PF.Ridge.mae | 0.071 | 0.0710047975964612 | 4.7975964612007e-06 | 5e-05 | pass |
| primary.retrospective.PF.Ridge.rmse | 0.0929 | 0.0929004098099491 | 4.0980994910067e-07 | 5e-05 | pass |
| primary.retrospective.PF.Ridge.r2_os | -0.212 | -0.212439775741647 | -0.000439775741647414 | 0.0005 | pass |
| primary.retrospective.PF.Ridge.cw_p_one_sided | 0.629 | 0.628750855951346 | -0.00024914404865406 | 0.0005 | pass |
| primary.retrospective.PF.Ridge.macro_f1 | 0.291 | 0.291497975708502 | 0.000497975708502019 | 0.0005 | pass |
| primary.retrospective.PF.Ridge.predicted_sideways | 76 | 76 | 0 | 0 | pass |
| primary.retrospective.PF.Ridge.ci_low | -0.503 | -0.50298703678083 | 1.29632191696594e-05 | 0.0005 | pass |
| primary.retrospective.PF.Ridge.ci_high | 0.014 | 0.0137642237978237 | -0.0002357762021763 | 0.0005 | pass |
| primary.retrospective.PF.Ridge.n | 82 | 82 | 0 | 0 | pass |
| primary.retrospective.PF.Ridge.cw_p_holm | 1 | 1 | 0 | 0.0005 | pass |
| primary.retrospective.PF.Forest.mae | 0.0677 | 0.0677311912168123 | 3.11912168123041e-05 | 5e-05 | pass |
| primary.retrospective.PF.Forest.rmse | 0.09 | 0.0899640738021311 | -3.59261978688935e-05 | 5e-05 | pass |
| primary.retrospective.PF.Forest.r2_os | -0.137 | -0.137007010118865 | -7.01011886508618e-06 | 0.0005 | pass |
| primary.retrospective.PF.Forest.cw_p_one_sided | 0.867 | 0.866856791922136 | -0.000143208077864276 | 0.0005 | pass |
| primary.retrospective.PF.Forest.macro_f1 | 0.265 | 0.264705882352941 | -0.000294117647058834 | 0.0005 | pass |
| primary.retrospective.PF.Forest.predicted_sideways | 82 | 82 | 0 | 0 | pass |
| primary.retrospective.PF.Forest.ci_low | -0.214 | -0.213740283877947 | 0.000259716122053083 | 0.0005 | pass |
| primary.retrospective.PF.Forest.ci_high | -0.045 | -0.0454646074497533 | -0.000464607449753303 | 0.0005 | pass |
| primary.retrospective.PF.Forest.n | 82 | 82 | 0 | 0 | pass |
| primary.retrospective.PF.Forest.cw_p_holm | 1 | 1 | 0 | 0.0005 | pass |
| primary.2026_check.P.Ridge.mae | 0.0513 | 0.0513340187279214 | 3.40187279214005e-05 | 5e-05 | pass |
| primary.2026_check.P.Ridge.rmse | 0.0632 | 0.0632078396091612 | 7.83960916118931e-06 | 5e-05 | pass |
| primary.2026_check.P.Ridge.r2_os | -0.023 | -0.0233365467521844 | -0.000336546752184402 | 0.0005 | pass |
| primary.2026_check.P.Ridge.macro_f1 | 0.256 | 0.256410256410256 | 0.000410256410256382 | 0.0005 | pass |
| primary.2026_check.P.Ridge.n | 8 | 8 | 0 | 0 | pass |
| primary.2026_check.P.Ridge.predicted_sideways | 8 | 8 | 0 | 0 | pass |
| primary.2026_check.P.Forest.mae | 0.063 | 0.0630076448243149 | 7.64482431489522e-06 | 5e-05 | pass |
| primary.2026_check.P.Forest.rmse | 0.072 | 0.0719724505589745 | -2.75494410254956e-05 | 5e-05 | pass |
| primary.2026_check.P.Forest.r2_os | -0.327 | -0.326811328935618 | 0.000188671064382417 | 0.0005 | pass |
| primary.2026_check.P.Forest.macro_f1 | 0.256 | 0.256410256410256 | 0.000410256410256382 | 0.0005 | pass |
| primary.2026_check.P.Forest.n | 8 | 8 | 0 | 0 | pass |
| primary.2026_check.P.Forest.predicted_sideways | 8 | 8 | 0 | 0 | pass |
| primary.2026_check.PF.Ridge.mae | 0.0565 | 0.0564739502688587 | -2.60497311413005e-05 | 5e-05 | pass |
| primary.2026_check.PF.Ridge.rmse | 0.0674 | 0.0673784763617275 | -2.15236382724998e-05 | 5e-05 | pass |
| primary.2026_check.PF.Ridge.r2_os | -0.163 | -0.16283732387685 | 0.000162676123149519 | 0.0005 | pass |
| primary.2026_check.PF.Ridge.macro_f1 | 0.256 | 0.256410256410256 | 0.000410256410256382 | 0.0005 | pass |
| primary.2026_check.PF.Ridge.n | 8 | 8 | 0 | 0 | pass |
| primary.2026_check.PF.Ridge.predicted_sideways | 8 | 8 | 0 | 0 | pass |
| primary.2026_check.PF.Forest.mae | 0.0633 | 0.0632897886640496 | -1.02113359503886e-05 | 5e-05 | pass |
| primary.2026_check.PF.Forest.rmse | 0.0746 | 0.0746023196557354 | 2.31965573539716e-06 | 5e-05 | pass |
| primary.2026_check.PF.Forest.r2_os | -0.426 | -0.425546059363551 | 0.00045394063644888 | 0.0005 | pass |
| primary.2026_check.PF.Forest.macro_f1 | 0.256 | 0.256410256410256 | 0.000410256410256382 | 0.0005 | pass |
| primary.2026_check.PF.Forest.n | 8 | 8 | 0 | 0 | pass |
| primary.2026_check.PF.Forest.predicted_sideways | 8 | 8 | 0 | 0 | pass |
| primary.retrospective.baseline.mae | 0.0655 | 0.0654596326931452 | -4.03673068548049e-05 | 5e-05 | pass |
| primary.retrospective.baseline.rmse | 0.0844 | 0.084369901488144 | -3.00985118560082e-05 | 5e-05 | pass |
| primary.2026_check.baseline.mae | 0.0521 | 0.0520627011814953 | -3.72988185046996e-05 | 5e-05 | pass |
| primary.2026_check.baseline.rmse | 0.0625 | 0.0624829757333353 | -1.70242666647016e-05 | 5e-05 | pass |
| primary.actual_classes.down | 15 | 15 | 0 | 0 | pass |
| primary.actual_classes.sideways | 54 | 54 | 0 | 0 | pass |
| primary.actual_classes.up | 13 | 13 | 0 | 0 | pass |
| primary.actual_classes.always_sideways_f1 | 0.265 | 0.264705882352941 | -0.000294117647058834 | 0.0005 | pass |
| primary.concentration.mean_half_width | 0.076 | 0.075958765940316 | -4.1234059683995e-05 | 0.0005 | pass |
| primary.concentration.P.Ridge.prediction_sd | 0.004 | 0.0038807576430236 | -0.0001192423569764 | 0.0005 | pass |
| primary.concentration.P.Ridge.expected_outside | 0 | 2.47028910689903e-72 | 2.47028910689903e-72 | 0.05 | pass |
| primary.concentration.PF.Forest.expected_outside | 0.1 | 0.0592284926003811 | -0.0407715073996189 | 0.05 | pass |
| primary.concentration.P.Forest.expected_outside | 2.5 | 2.50429048103728 | 0.00429048103728391 | 0.05 | pass |
| primary.concentration.PF.Ridge.expected_outside | 2.9 | 2.87302594571825 | -0.0269740542817467 | 0.05 | pass |
| gate.retrospective.n | 82 | 82 | 0 | 0 | pass |
| gate.retrospective.r2_os | -0.0194 | -0.0194456229020814 | -4.56229020814047e-05 | 5e-05 | pass |
| gate.retrospective.cw_p_one_sided | 0.972 | 0.97156302157455 | -0.000436978425450429 | 0.0005 | pass |
| gate.full.n | 90 | 90 | 0 | 0 | pass |
| gate.full.r2_os | -0.0196 | -0.0196432466181404 | -4.32466181404315e-05 | 5e-05 | pass |
| gate.full.cw_p_one_sided | 0.978 | 0.977514102741473 | -0.000485897258527102 | 0.0005 | pass |
| primary.minimum_detectable_correlation | 0.36 | 0.358970493990573 | -0.00102950600942653 | 0.005 | pass |
| supplementary.legal.r2_os | -0.019 | -0.0194456229020814 | -0.000445622902081399 | 0.0005 | pass |
| supplementary.legal.mae | 0.0657 | 0.0657378012984242 | 3.7801298424206e-05 | 5e-05 | pass |
| supplementary.legal.cw_p_one_sided | 0.972 | 0.97156302157455 | -0.000436978425450429 | 0.0005 | pass |
| supplementary.leakage.r2_os | 0.539 | 0.539304165552038 | 0.000304165552037716 | 0.0005 | pass |
| supplementary.leakage.mae | 0.0447 | 0.0446827824772636 | -1.72175227363958e-05 | 5e-05 | pass |
| supplementary.power.0.approval_rate | 0.034 | 0.034 | 0 | 0.0005 | pass |
| supplementary.power.0.replications | 500 | 500 | 0 | 0 | pass |
| supplementary.power.0.005.approval_rate | 0.1 | 0.1 | 0 | 0.0005 | pass |
| supplementary.power.0.005.replications | 500 | 500 | 0 | 0 | pass |
| supplementary.power.0.01.approval_rate | 0.138 | 0.138 | 0 | 0.0005 | pass |
| supplementary.power.0.01.replications | 500 | 500 | 0 | 0 | pass |
| supplementary.power.0.02.approval_rate | 0.276 | 0.276 | 0 | 0.0005 | pass |
| supplementary.power.0.02.replications | 500 | 500 | 0 | 0 | pass |
| supplementary.power.0.05.approval_rate | 0.608 | 0.608 | 0 | 0.0005 | pass |
| supplementary.power.0.05.replications | 500 | 500 | 0 | 0 | pass |
| supplementary.power.0.10.approval_rate | 0.864 | 0.864 | 0 | 0.0005 | pass |
| supplementary.power.0.10.replications | 500 | 500 | 0 | 0 | pass |
| supplementary.power.0.20.approval_rate | 0.992 | 0.992 | 0 | 0.0005 | pass |
| supplementary.power.0.20.replications | 500 | 500 | 0 | 0 | pass |
| supplementary.power.null.wilson_low | 0.021 | 0.0213345198085321 | 0.000334519808532097 | 0.0005 | pass |
| supplementary.power.null.wilson_high | 0.054 | 0.0537713655016345 | -0.0002286344983655 | 0.0005 | pass |
| exploratory.regressors.P.OLS.r2_os | -0.02 | -0.0196801754993143 | 0.000319824500685701 | 0.0005 | pass |
| exploratory.regressors.P.OLS.cw_p_one_sided | 0.971 | 0.971448470536703 | 0.000448470536702605 | 0.0005 | pass |
| exploratory.regressors.P.OLS.macro_f1 | 0.265 | 0.264705882352941 | -0.000294117647058834 | 0.0005 | pass |
| exploratory.regressors.P.OLS.predicted_sideways | 82 | 82 | 0 | 0 | pass |
| exploratory.regressors.P.kNN.r2_os | -0.399 | -0.398507819686934 | 0.000492180313066248 | 0.0005 | pass |
| exploratory.regressors.P.kNN.cw_p_one_sided | 0.753 | 0.753244660673322 | 0.000244660673322294 | 0.0005 | pass |
| exploratory.regressors.P.kNN.macro_f1 | 0.331 | 0.330592105263158 | -0.000407894736842107 | 0.0005 | pass |
| exploratory.regressors.P.kNN.predicted_sideways | 74 | 74 | 0 | 0 | pass |
| exploratory.regressors.P.Tree.r2_os | -1.97 | -1.97043469352322 | -0.000434693523217122 | 0.0005 | pass |
| exploratory.regressors.P.Tree.cw_p_one_sided | 0.847 | 0.846908245505511 | -9.17544944888382e-05 | 0.0005 | pass |
| exploratory.regressors.P.Tree.macro_f1 | 0.284 | 0.283660130718954 | -0.00033986928104579 | 0.0005 | pass |
| exploratory.regressors.P.Tree.predicted_sideways | 46 | 46 | 0 | 0 | pass |
| exploratory.regressors.P.SVR.r2_os | -0.294 | -0.293691750048164 | 0.000308249951835871 | 0.0005 | pass |
| exploratory.regressors.P.SVR.cw_p_one_sided | 0.783 | 0.783009940966633 | 9.94096663309296e-06 | 0.0005 | pass |
| exploratory.regressors.P.SVR.macro_f1 | 0.26 | 0.259541984732824 | -0.000458015267175593 | 0.0005 | pass |
| exploratory.regressors.P.SVR.predicted_sideways | 77 | 77 | 0 | 0 | pass |
| exploratory.regressors.P.MLP.r2_os | -0.161 | -0.160751894395658 | 0.000248105604341992 | 0.0005 | pass |
| exploratory.regressors.P.MLP.cw_p_one_sided | 0.142 | 0.142287265410659 | 0.000287265410659404 | 0.0005 | pass |
| exploratory.regressors.P.MLP.macro_f1 | 0.298 | 0.297688666109719 | -0.000311333890281262 | 0.0005 | pass |
| exploratory.regressors.P.MLP.predicted_sideways | 79 | 79 | 0 | 0 | pass |
| exploratory.regressors.PF.OLS.r2_os | -0.225 | -0.225484437178856 | -0.000484437178856406 | 0.0005 | pass |
| exploratory.regressors.PF.OLS.cw_p_one_sided | 0.641 | 0.640922900038082 | -7.70999619181811e-05 | 0.0005 | pass |
| exploratory.regressors.PF.OLS.macro_f1 | 0.291 | 0.291497975708502 | 0.000497975708502019 | 0.0005 | pass |
| exploratory.regressors.PF.OLS.predicted_sideways | 76 | 76 | 0 | 0 | pass |
| exploratory.regressors.PF.kNN.r2_os | -0.273 | -0.272742749948271 | 0.000257250051728719 | 0.0005 | pass |
| exploratory.regressors.PF.kNN.cw_p_one_sided | 0.918 | 0.917538969313379 | -0.000461030686620845 | 0.0005 | pass |
| exploratory.regressors.PF.kNN.macro_f1 | 0.258 | 0.257575757575758 | -0.000424242424242494 | 0.0005 | pass |
| exploratory.regressors.PF.kNN.predicted_sideways | 78 | 78 | 0 | 0 | pass |
| exploratory.regressors.PF.Tree.r2_os | -1.143 | -1.14267963049909 | 0.000320369500913964 | 0.0005 | pass |
| exploratory.regressors.PF.Tree.cw_p_one_sided | 0.2976 | 0.297606949770757 | 6.94977075721415e-06 | 0.0005 | pass |
| exploratory.regressors.PF.Tree.macro_f1 | 0.4135 | 0.413539165237278 | 3.91652372784268e-05 | 0.0005 | pass |
| exploratory.regressors.PF.Tree.predicted_sideways | 52 | 52 | 0 | 0 | pass |
| exploratory.regressors.PF.SVR.r2_os | -0.236 | -0.235892839110679 | 0.000107160889321278 | 0.0005 | pass |
| exploratory.regressors.PF.SVR.cw_p_one_sided | 0.41 | 0.409689816563463 | -0.000310183436536549 | 0.0005 | pass |
| exploratory.regressors.PF.SVR.macro_f1 | 0.39 | 0.389818140996857 | -0.000181859003143214 | 0.0005 | pass |
| exploratory.regressors.PF.SVR.predicted_sideways | 77 | 77 | 0 | 0 | pass |
| exploratory.regressors.PF.MLP.r2_os | -6.011 | -6.01120733396995 | -0.000207333969953538 | 0.0005 | pass |
| exploratory.regressors.PF.MLP.cw_p_one_sided | 0.613 | 0.613281166339987 | 0.000281166339987426 | 0.0005 | pass |
| exploratory.regressors.PF.MLP.macro_f1 | 0.34 | 0.339507466456026 | -0.000492533543973939 | 0.0005 | pass |
| exploratory.regressors.PF.MLP.predicted_sideways | 35 | 35 | 0 | 0 | pass |
| exploratory.earlier.original.one_sigma.majority_f1 | 0.292 | 0.292237442922374 | 0.000237442922374431 | 0.0005 | pass |
| exploratory.earlier.original.one_sigma.median_f1 | 0.292 | 0.292237442922374 | 0.000237442922374431 | 0.0005 | pass |
| exploratory.earlier.original.one_sigma.best_f1 | 0.394 | 0.393643914770675 | -0.000356085229324732 | 0.0005 | pass |
| exploratory.earlier.original.quartile.majority_f1 | 0.259 | 0.258706467661691 | -0.000293532338308533 | 0.0005 | pass |
| exploratory.earlier.original.quartile.median_f1 | 0.373 | 0.372695852534562 | -0.000304147465437721 | 0.0005 | pass |
| exploratory.earlier.original.quartile.best_f1 | 0.46 | 0.459512231063955 | -0.000487768936044797 | 0.0005 | pass |
| exploratory.earlier.original.five_class.majority_f1 | 0.155 | 0.155223880597015 | 0.000223880597014892 | 0.0005 | pass |
| exploratory.earlier.original.five_class.median_f1 | 0.208 | 0.207725195341294 | -0.00027480465870558 | 0.0005 | pass |
| exploratory.earlier.original.five_class.best_f1 | 0.232 | 0.23183023872679 | -0.000169761273209612 | 0.0005 | pass |
| exploratory.earlier.point-in-time.one_sigma.majority_f1 | 0.297 | 0.297297297297297 | 0.000297297297297328 | 0.0005 | pass |
| exploratory.earlier.point-in-time.one_sigma.median_f1 | 0.321 | 0.321078431372549 | 7.84313725489816e-05 | 0.0005 | pass |
| exploratory.earlier.point-in-time.one_sigma.best_f1 | 0.393 | 0.393336281881173 | 0.000336281881173461 | 0.0005 | pass |
| exploratory.earlier.point-in-time.quartile.majority_f1 | 0.265 | 0.264705882352941 | -0.000294117647058834 | 0.0005 | pass |
| exploratory.earlier.point-in-time.quartile.median_f1 | 0.291 | 0.290719696969697 | -0.000280303030303075 | 0.0005 | pass |
| exploratory.earlier.point-in-time.quartile.best_f1 | 0.353 | 0.352516619183286 | -0.000483380816714174 | 0.0005 | pass |
| exploratory.earlier.point-in-time.five_class.majority_f1 | 0.159 | 0.158823529411765 | -0.000176470588235306 | 0.0005 | pass |
| exploratory.earlier.point-in-time.five_class.median_f1 | 0.183 | 0.183333333333333 | 0.000333333333333297 | 0.0005 | pass |
| exploratory.earlier.point-in-time.five_class.best_f1 | 0.217 | 0.217142857142857 | 0.000142857142857111 | 0.0005 | pass |
| exploratory.permutation.original.p | 0.0615 | 0.0615 | 0 | 5e-05 | pass |
| exploratory.permutation.original.null_max95 | 0.462 | 0.462190344073568 | 0.000190344073567661 | 0.0005 | pass |
| exploratory.permutation.original.resamples | 2000 | 2000 | 0 | 0 | pass |
| exploratory.permutation.point-in-time.p | 0.527 | 0.527 | 0 | 0.0005 | pass |
| exploratory.permutation.point-in-time.resamples | 2000 | 2000 | 0 | 0 | pass |
| exploratory.regressors.P.MLP.ci_low | -0.434 | -0.434482263282434 | -0.000482263282433615 | 0.0005 | pass |
| exploratory.regressors.P.MLP.ci_high | 0.014 | 0.0144520033061783 | 0.000452003306178301 | 0.0005 | pass |
| exploratory.regressors.P.OLS.ci_low | -0.041 | -0.0408494167191147 | 0.000150583280885297 | 0.0005 | pass |
| exploratory.regressors.P.OLS.ci_high | -0.004 | -0.0044192077788284 | -0.0004192077788284 | 0.0005 | pass |
| exploratory.regressors.P.SVR.ci_low | -0.604 | -0.603645536531264 | 0.000354463468735577 | 0.0005 | pass |
| exploratory.regressors.P.SVR.ci_high | -0.031 | -0.0307510738592586 | 0.000248926140741401 | 0.0005 | pass |
| exploratory.regressors.P.Tree.ci_low | -3.088 | -3.08771211857452 | 0.000287881425476311 | 0.0005 | pass |
| exploratory.regressors.P.Tree.ci_high | -1.147 | -1.14691351767366 | 8.64823263369008e-05 | 0.0005 | pass |
| exploratory.regressors.P.kNN.ci_low | -0.649 | -0.649082993556839 | -8.29935568393836e-05 | 0.0005 | pass |
| exploratory.regressors.P.kNN.ci_high | -0.163 | -0.162927120399466 | 7.28796005340926e-05 | 0.0005 | pass |
| exploratory.regressors.PF.MLP.ci_low | -12.15 | -12.1537370955089 | -0.00373709550888712 | 0.005 | pass |
| exploratory.regressors.PF.MLP.ci_high | -2.2 | -2.19953663340263 | 0.00046336659736701 | 0.005 | pass |
| exploratory.regressors.PF.OLS.ci_low | -0.537 | -0.536866310842196 | 0.000133689157804096 | 0.0005 | pass |
| exploratory.regressors.PF.OLS.ci_high | 0.014 | 0.0138255549042343 | -0.000174445095765698 | 0.0005 | pass |
| exploratory.regressors.PF.SVR.ci_low | -0.707 | -0.707458232554209 | -0.000458232554209403 | 0.0005 | pass |
| exploratory.regressors.PF.SVR.ci_high | 0.039 | 0.0388800879806254 | -0.000119912019374599 | 0.0005 | pass |
| exploratory.regressors.PF.Tree.ci_low | -1.999 | -1.99926142818818 | -0.000261428188183421 | 0.0005 | pass |
| exploratory.regressors.PF.Tree.ci_high | -0.481 | -0.480841595899777 | 0.000158404100223331 | 0.0005 | pass |
| exploratory.regressors.PF.kNN.ci_low | -0.451 | -0.450878238631813 | 0.000121761368187034 | 0.0005 | pass |
| exploratory.regressors.PF.kNN.ci_high | -0.128 | -0.127923854469923 | 7.61455300773983e-05 | 0.0005 | pass |
| distribution.scheme_probs.one_sigma.class_1 | 0.159 | 0.158655253931457 | -0.000344746068543011 | 0.0005 | pass |
| distribution.scheme_probs.one_sigma.class_2 | 0.683 | 0.682689492137086 | -0.0003105078629142 | 0.0005 | pass |
| distribution.scheme_probs.one_sigma.class_3 | 0.159 | 0.158655253931457 | -0.000344746068543011 | 0.0005 | pass |
| distribution.scheme_probs.quartile.class_1 | 0.25 | 0.249996742863699 | -3.25713630089375e-06 | 0.0005 | pass |
| distribution.scheme_probs.quartile.class_2 | 0.5 | 0.500006514272602 | 6.5142726017875e-06 | 0.0005 | pass |
| distribution.scheme_probs.quartile.class_3 | 0.25 | 0.249996742863699 | -3.25713630089375e-06 | 0.0005 | pass |
| distribution.scheme_probs.one_two_sigma.class_1 | 0.023 | 0.0227501319481791 | -0.000249868051820899 | 0.0005 | pass |
| distribution.scheme_probs.one_two_sigma.class_2 | 0.136 | 0.135905121983278 | -9.48780167221996e-05 | 0.0005 | pass |
| distribution.scheme_probs.one_two_sigma.class_3 | 0.683 | 0.682689492137086 | -0.0003105078629142 | 0.0005 | pass |
| distribution.scheme_probs.one_two_sigma.class_4 | 0.136 | 0.135905121983278 | -9.48780167221996e-05 | 0.0005 | pass |
| distribution.scheme_probs.one_two_sigma.class_5 | 0.023 | 0.0227501319481792 | -0.000249868051820798 | 0.0005 | pass |
| distribution.scheme_probs.five_class.class_1 | 0.05 | 0.0499952174683463 | -4.78253165370202e-06 | 0.0005 | pass |
| distribution.scheme_probs.five_class.class_2 | 0.2 | 0.200001525395353 | 1.52539535278051e-06 | 0.0005 | pass |
| distribution.scheme_probs.five_class.class_3 | 0.5 | 0.500006514272602 | 6.5142726017875e-06 | 0.0005 | pass |
| distribution.scheme_probs.five_class.class_4 | 0.2 | 0.200001525395353 | 1.52539535269725e-06 | 0.0005 | pass |
| distribution.scheme_probs.five_class.class_5 | 0.05 | 0.0499952174683463 | -4.78253165370202e-06 | 0.0005 | pass |
| distribution.scheme_probs.one_ninetyfive.class_1 | 0.05 | 0.0499952174683463 | -4.78253165370202e-06 | 0.0005 | pass |
| distribution.scheme_probs.one_ninetyfive.class_2 | 0.109 | 0.108660036463111 | -0.000339963536889296 | 0.0005 | pass |
| distribution.scheme_probs.one_ninetyfive.class_3 | 0.683 | 0.682689492137086 | -0.0003105078629142 | 0.0005 | pass |
| distribution.scheme_probs.one_ninetyfive.class_4 | 0.109 | 0.108660036463111 | -0.000339963536889296 | 0.0005 | pass |
| distribution.scheme_probs.one_ninetyfive.class_5 | 0.05 | 0.0499952174683463 | -4.78253165370202e-06 | 0.0005 | pass |
| distribution.scheme_probs.quartile_two_sigma.class_1 | 0.023 | 0.0227501319481791 | -0.000249868051820899 | 0.0005 | pass |
| distribution.scheme_probs.quartile_two_sigma.class_2 | 0.227 | 0.22724661091552 | 0.00024661091551989 | 0.0005 | pass |
| distribution.scheme_probs.quartile_two_sigma.class_3 | 0.5 | 0.500006514272602 | 6.5142726017875e-06 | 0.0005 | pass |
| distribution.scheme_probs.quartile_two_sigma.class_4 | 0.227 | 0.22724661091552 | 0.00024661091551989 | 0.0005 | pass |
| distribution.scheme_probs.quartile_two_sigma.class_5 | 0.023 | 0.0227501319481792 | -0.000249868051820798 | 0.0005 | pass |

Tracked payload bytes: 4902639
