"""Paths resolved from this file's location. The module reads no data files."""
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = MODULE_DIR / "templates"
