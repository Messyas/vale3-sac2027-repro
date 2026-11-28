"""v2 multi-asset, sequential-gate, and economic-evaluation package."""

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[3]
V2_CONFIG = yaml.safe_load((ROOT / "config/v2_assets.yaml").read_text(encoding="utf-8"))
V2_DATA = ROOT / "data/v2"
V2_SNAPSHOT = V2_DATA / "snapshot"
V2_PROCESSED = V2_DATA / "processed"
V2_OUTPUT = ROOT / "results/v2"
V2_FIGURES = V2_OUTPUT / "figures"
V2_TABLES = V2_OUTPUT / "tables"

