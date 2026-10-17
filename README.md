# VALE3 monthly-forecast reproduction artifact

## Quick start

The canonical environment is **Linux, Python 3.12**, with the exact versions in `requirements.txt`: NumPy 2.3.4, pandas 2.3.3, SciPy 1.18.1, scikit-learn 1.7.2 and Matplotlib 3.10.7. `requirements-lock.txt` additionally pins the resolved transitive dependencies used in validation. With GNU Make installed:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
make all PYTHON=.venv/bin/python
```

Allow about five minutes on an AMD Ryzen 5 5600 CPU; the measured run is recorded in [validation](docs/VALIDATION.md). Installation requires internet access; `make all` uses the bundled snapshot without network access. Run `.venv/bin/python -m pytest -q` afterward.

Windows users can run these same commands inside Ubuntu under WSL. A `Dockerfile` based on `python:3.12-slim` is also provided: build with `docker build -t vale3-repro .`, then use `docker run --rm --network none vale3-repro` and `docker run --rm --network none vale3-repro python -m pytest -q`. The Docker recipe is provided for portability; the validated execution used Ubuntu under WSL. Native Windows runs are sensitivity checks for Table 5, because default kNN chooses different neighbors in exact-distance ties. No tie rule was added. Canonical-only tests warn and skip outside the pinned Linux environment.

## Result locations

- `data/processed/`: reconstructed dataset, filing records and accounting availability audit.
- `results/output/primary/`: forecasts, metrics, exclusions, coverage and dataset digest.
- `results/output/supplementary/`: leakage control, circular bootstrap and gate simulation.
- `results/output/distribution/`: target distribution statistics and Gaussian class probabilities.
- `results/output/diagnostics/`: forecast concentration, training bands and gate decisions.
- `results/output/exploratory/`: additional regressors, earlier classifiers and 2,000 label permutations.
- `results/output/tables/`: Tables 1-5, full-precision CSVs and booktabs LaTeX fragments.
- `figures/`: the seven retained paper figures as white-background PNGs at 300 dpi.
- `results/output/comparison.csv` and `source_comparison.csv`: every publication and independent-reference comparison.

Generated results are ignored by Git. `results/expected/` contains independently frozen references and reference images; historical corrections are recorded in `docs/validation/reference_revisions/`.

## Paper-to-code map

[The detailed map](docs/PAPER_MAP.md) links data engineering to `dataset/build.py`, accounting availability to `dataset/accounting.py`, Table 3 to `evaluation/primary.py`, supplementary experiments to `evaluation/supplementary.py`, and Tables 4-5 to `evaluation/exploratory.py`. `analysis/distribution.py` produces the distribution diagnostics; `tables.py` and `figures.py` export the paper artifacts. The removed cumulative-error figure and paragraph are not regenerated.

## Data

Yahoo Finance supplies adjusted daily closes, CVM supplies consolidated filings for company code 4170, and FRED supplies the diagnostic iron-ore series. Decisions occur at the last B3 session each month. Peers use the last US close strictly before that decision. CVM values become available one calendar day after receipt, and training excludes labels not known at the decision.

The frozen snapshot preserves the exact input bytes because providers revise historical data. Its 37 files are verified against `data/MANIFEST.json`; no full CVM archives are bundled. The dataset must have SHA-256 `ef088f8ff8c1556f1ab3b2c0f2832f87846ebe501e68e68f30950cff8e83ccf1`. See [data rules](docs/DATA.md).

## Live reconstruction

Use `python run.py collect` to retrieve all sources into `results/output/live/raw/`. Use `python run.py rebuild-live` to collect, rebuild and evaluate current inputs. The latter writes `results/output/live/DIFF.md`, a column-level difference CSV and a newly evaluated Table 3. Every download records URL, retrieval time in UTC, bytes and SHA-256. Full CVM archives exist only temporarily and are reduced deterministically to company rows.

Live results are not required to match the frozen digest. Source revisions and shorter price/diagnostic warm-up histories can change rows and metrics. The immutable snapshot is never overwritten. Network failures identify their source URL after at most three attempts.

## Primary and exploratory analyses

The four fixed configurations are P/PF crossed with standardized Ridge or Random Forest, with expanding windows and at least 72 known targets. The benchmark is the training historical mean. Holm adjustment applies to the four retrospective primary tests. Additional regressors and the earlier discretized-input classification pipeline are exploratory and use unadjusted p-values. Their deterministic bootstrap/permutation draw order is documented in [the protocol](docs/PROTOCOL.md).

## Known data limitations

Yahoo adjusted prices can be revised and corporate actions were not independently reconciled. CVM archives do not certify recovery of every historical filing version. The current FRED vintage with an assumed publication lag does not reconstruct historical releases, so iron ore is excluded from the primary feature blocks. Raw public inputs retain their original source language and bytes. Exact Table 5 reproduction requires the pinned Linux environment because its discretized inputs contain tied neighbors.
