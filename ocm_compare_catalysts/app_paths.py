"""Resolved file paths for the module."""
import os

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(MODULE_DIR, "data", "OCM-data.csv")
