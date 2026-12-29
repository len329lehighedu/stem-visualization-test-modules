"""Paths used by the module, derived from this file's location."""
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
DATA_DIR = MODULE_DIR / "data"
TEMPLATE_DIR = MODULE_DIR / "templates"
FRAGMENT_DIR = TEMPLATE_DIR / "fragment"
