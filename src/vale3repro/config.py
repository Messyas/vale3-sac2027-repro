"""Load the fixed study specification."""

from pathlib import Path
import sys
from importlib.metadata import version
import warnings
import yaml

ROOT = Path(__file__).resolve().parents[2]
STUDY = yaml.safe_load((ROOT / "config/study.yaml").read_text(encoding="utf-8"))
DATASET = ROOT / "data/processed/dataset.csv"
REPRODUCED = ROOT / "results/output/primary"
FROZEN = ROOT / "results/expected/primary"
FIGURES = ROOT / "figures"
MIN_TRAIN = STUDY["study"]["min_train"]
FOREST_SEED = STUDY["models"]["seed"]
BOOTSTRAP_SEED = STUDY["inference"]["bootstrap_seed"]
SIMULATION_SEED = STUDY["inference"]["simulation_seed"]
END_YEAR = STUDY["study"]["end_year"]
LAST_DECISION_MONTH = STUDY["study"]["last_decision_month"]

OUTPUT = ROOT / "results/output"

PINNED = {
    "numpy": "2.3.4",
    "pandas": "2.3.3",
    "scipy": "1.18.1",
    "scikit-learn": "1.7.2",
    "matplotlib": "3.10.7",
}
ENVIRONMENT = {name: version(name) for name in PINNED}
CANONICAL = (
    sys.platform.startswith("linux")
    and sys.version_info[:2] == (3, 12)
    and ENVIRONMENT == PINNED
)


def require_canonical_comparison():
    if not CANONICAL:
        warnings.warn(
            "Table 5 is canonical only on Linux with the pinned dependencies; native-platform results are a sensitivity analysis.",
            RuntimeWarning,
            stacklevel=2,
        )
    return CANONICAL
