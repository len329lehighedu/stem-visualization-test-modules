"""Paths for the SINDy module, derived from this file's location."""
import os

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(MODULE_DIR, "data")
TEMPLATES_DIR = os.path.join(MODULE_DIR, "templates")


def data_dir():
    """Return the data directory, creating it on demand."""
    os.makedirs(DATA_DIR, exist_ok=True)
    return DATA_DIR
