"""Configuration loader for the Bridge Deterioration & Maintenance Planning project."""

from pathlib import Path
from typing import Any, Dict
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EDA_OUTPUT_DIR = OUTPUTS_DIR / "eda"
EVAL_OUTPUT_DIR = OUTPUTS_DIR / "evaluation"
PLAN_OUTPUT_DIR = OUTPUTS_DIR / "maintenance"


def load_config(config_path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Load YAML project configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(cfg: Dict[str, Any], config_path: Path = CONFIG_PATH) -> None:
    """Persist YAML project configuration."""
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
