"""Paths resolved from this file. The town is built in, so no data files are needed."""
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = MODULE_DIR / "templates"
DATA_DIR = MODULE_DIR / "data"
