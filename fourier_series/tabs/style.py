"""Line colours used by the tabs, taken from the design kit so one meaning keeps one colour."""
from module_theme import COLORS

CURVE = {
    "target": COLORS["truth"],
    "approx": COLORS["prediction"],
    "compare": COLORS["train"],
    "error": COLORS["validation"],
    "mse": COLORS["accent"],
    "overshoot": COLORS["prediction"],
    "bars": COLORS["train"],
    "square": COLORS["train"],
    "triangular": COLORS["validation"],
    "sawtooth": COLORS["accent"],
    "harmonic": COLORS["muted"],
}
