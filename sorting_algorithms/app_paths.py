"""Paths resolved from this file's location; the module needs no data folder."""

from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parent
TEMPLATES_DIR = MODULE_ROOT / "templates"
