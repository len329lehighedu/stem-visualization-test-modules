"""Paths used by the module, built from this file's location."""
import os

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(MODULE_DIR, "data")
TEMPLATE_DIR = os.path.join(MODULE_DIR, "templates")
FRAGMENT_DIR = os.path.join(TEMPLATE_DIR, "fragment")
