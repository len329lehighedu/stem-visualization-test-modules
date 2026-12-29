"""Resolve module paths relative to this file."""

import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
TEMPLATES_DIR = os.path.join(ROOT, "templates")
SAMPLE_CSV = os.path.join(DATA_DIR, "houses_sample.csv")
