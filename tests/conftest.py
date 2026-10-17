"""Generate missing offline outputs once for tests on a fresh checkout."""

import pytest
from vale3repro import config
from vale3repro.evaluation import primary


@pytest.fixture(scope="session", autouse=True)
def reproduced_results():
    if not (config.REPRODUCED / "metrics.csv").exists():
        primary.main()
    from vale3repro.evaluation import supplementary, exploratory
    from vale3repro.analysis import distribution, diagnostics

    if not (config.OUTPUT / "supplementary/leakage.csv").exists():
        supplementary.main()
    if not (config.OUTPUT / "distribution/numbers.json").exists():
        distribution.main()
    if not (config.OUTPUT / "diagnostics/gate.json").exists():
        diagnostics.main()
    if not (config.OUTPUT / "exploratory/permutation.csv").exists():
        exploratory.main()

    from vale3repro import tables, figures

    if not (config.OUTPUT / "tables/table5.csv").exists():
        tables.main()
    if not (config.FIGURES / "fig09_gate_power.png").exists():
        figures.main()
