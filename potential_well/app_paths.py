"""Filesystem paths for the module, derived from this file's location."""

import os

MODULE_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(MODULE_ROOT, "data")
TEMPLATES_DIR = os.path.join(MODULE_ROOT, "templates")
