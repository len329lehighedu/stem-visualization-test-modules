"""Well plot colours, named by role and drawn from the design kit palette."""

from module_theme import COLORS as KIT

COLORS = {
    "wall": KIT["truth"],       # potential walls and the well outline
    "wave": KIT["prediction"],  # wave functions and leakage curves
    "level": KIT["train"],      # energy levels and computed markers
    "shade": KIT["validation"], # outside-the-well shading and second curves
    "turning": KIT["muted"],    # classical turning points
}
