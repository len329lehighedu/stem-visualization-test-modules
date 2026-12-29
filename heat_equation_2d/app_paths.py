"""Resolve module paths relative to this file."""

import os

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(MODULE_DIR, "data")
TEMPLATE_DIR = os.path.join(MODULE_DIR, "templates")
