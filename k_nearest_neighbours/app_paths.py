"""Paths for the kNN module. Data are simulated, so no data files are needed."""
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ENGINE_DIR = MODULE_DIR / "engine"
TEMPLATE_DIR = MODULE_DIR / "templates"
