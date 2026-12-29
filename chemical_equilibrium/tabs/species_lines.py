"""Concentration lines shared by the tabs.

The species of a reaction differ from one reaction to the next, so each plot keeps a fixed
number of line slots. show_species points the slots at the species columns of the data.
"""

from bokeh.core.properties import value
from bokeh.models import Legend, LegendItem

from module_theme import PALETTE

MAX_SPECIES = 3  # the largest built-in reaction has three species


def species_lines(plot, source, dashed: bool = False):
    """Draw MAX_SPECIES line slots from source (column "t" and one column per species).

    Returns (lines, items): the renderers and their legend items, hidden until show_species.
    """
    lines, items = [], []
    for i in range(MAX_SPECIES):
        line = plot.line("t", "t", source=source, color=PALETTE[i],
                         line_width=1.6 if dashed else 2.2,
                         line_dash="dashed" if dashed else "solid", visible=False)
        lines.append(line)
        items.append(LegendItem(label=value(""), renderers=[line], visible=False))
    plot.add_layout(Legend(items=items, orientation="horizontal", click_policy="hide",
                           border_line_color=None), "above")
    return lines, items


def show_species(lines, items, names, suffix: str = "") -> None:
    """Point the slots at these species, label them, and hide the spare slots."""
    for i, (line, item) in enumerate(zip(lines, items)):
        on = i < len(names)
        line.visible = on
        item.visible = on
        if on:
            line.glyph.y = names[i]
            item.label = value(f"{names[i]}{suffix}")


def time_data(sim: dict, names: list) -> dict:
    """Columns for the lines: time and one concentration column per species."""
    return {"t": sim["t"], **{sp: sim[f"c_{sp}"] for sp in names}}


def settle_data(sim: dict, names: list) -> dict:
    """A flat line at each species' final level, from t = 0 to the end of the run."""
    end = float(sim["t"][-1])
    return {"t": [0.0, end], **{sp: [sim["final"][sp]] * 2 for sp in names}}


def fit_y_range(plot, source, names) -> None:
    """Scale the y-axis to the data so small concentrations are visible, not flat at zero."""
    values = [v for name in names for v in source.data.get(name, []) if v == v]
    if values:
        top = max(values)
        plot.y_range.start = 0.0
        plot.y_range.end = top * 1.15 if top > 0 else 1.0
