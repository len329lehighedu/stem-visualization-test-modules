"""Series colours for this module, built from the design kit's COLORS.

The kit only names the meaning of its colours (truth, prediction, ...). This module
needs names for its own series, so each one maps to a kit colour and keeps one meaning
in every tab. Only the kit's own COLORS keys are read here, so a change in the kit
shows up in one place.
"""
from module_theme import COLORS

SERIES = {
    "true": COLORS["truth"],         # the exact (true) period or angle
    "small": COLORS["prediction"],   # the small-angle model
    "error": COLORS["train"],        # the signed percent error
    "marker": COLORS["muted"],       # tolerance marker lines
    "guess": COLORS["validation"],   # the learner's guess
}
