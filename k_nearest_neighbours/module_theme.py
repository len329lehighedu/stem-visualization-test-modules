"""Plot style and layout sizes shared by every tab (Module Foundry design kit, after the SINDy module).

Use these instead of choosing sizes and colours per plot, so data, model and controls read the same way in every tab:

    from module_theme import THEME, tab_layout, control_panel, draw_points, draw_model, status_div, ok, error
    curdoc().theme = THEME          # once, in the entry file, before add_root

    p = figure(title="Data and model", x_axis_label="time (s)", y_axis_label="height (m)")
    draw_points(p, train_source, "t", "y", "train")           # every sample a dot: training blue, validation orange, test purple
    draw_points(p, validation_source, "t", "y", "validation")
    draw_model(p, model_source, "t", "y", "Model")            # a thick line in a colour no data has
    panel = control_panel(("1 Data", [system, noise, share]), ("2 Model", [degree]), ("3 Run", [train_button, status]))
    layout = tab_layout(panel, p, [residuals, parity], runs_table, intro="Blue points teach the model, orange points check it.")

Everything here is a starting point: draw anything else the topic asks for with Bokeh itself.
"""

from bokeh.layouts import column, row
from bokeh.models import CheckboxButtonGroup, ColumnDataSource, Div, HoverTool, LayoutDOM, Legend, LegendItem, Plot, Row
from bokeh.core.properties import value
from bokeh.themes import Theme

CONTROL_WIDTH = 320       # the control panel at the left of every tab
MAIN_HEIGHT = 460         # the least height of the tab's main plot; it grows with the control panel beside it
DIAGNOSTIC_HEIGHT = 260   # plots in a row below
# Categories and variables. Without the blue and orange of training and validation data, which would read as a split.
PALETTE = ["#7b2d8b", "#00a37a", "#c98a00", "#c2185b", "#3b5bdb", "#8c564b", "#5b8c00", "#e377c2", "#4b5563", "#0e7490"]
MODEL_COLORS = ["#c2185b", "#4a148c", "#00a37a", "#111111"]  # model lines, one per variable; told from the data by colour-blind readers too

# One meaning, one colour, in every tab.
class _Colors(dict):
    """A name of the module's own, such as COLORS["supply"], gets a colour of the palette and keeps it in every tab."""

    def __missing__(self, name):
        free = [colour for colour in PALETTE if colour not in self.values()]
        self[name] = free[0] if free else PALETTE[len(self) % len(PALETTE)]
        return self[name]


COLORS = _Colors({
    "train": "#1f77b4",       # training data / fitted on
    "validation": "#ff7f0e",  # held back to choose settings
    "test": "#7b2d8b",        # never seen by the model, for the final score
    "data": "#1f77b4",        # measurements without a split
    "truth": "#2c3e50",       # exact or reference solution, dashed
    "prediction": "#c2185b",  # model output
    "accent": "#00a37a",
    "muted": "#8a94a0",
})
FOCUS_WIDTH, CONTEXT_WIDTH = 2.8, 1.3   # line widths: the selected series and the others

THEME = Theme(json={
    "attrs": {
        "Plot": {"background_fill_color": "#ffffff", "border_fill_color": "#ffffff", "outline_line_color": "#e2e6ea",
                 "min_border_left": 50},
        "Title": {"text_font_size": "14px", "text_color": "#2c3e50", "text_font_style": "bold"},
        "Axis": {"axis_label_text_font_size": "13px", "axis_label_text_color": "#4f5f6f", "axis_label_text_font_style": "normal",
                 "major_label_text_font_size": "12px", "major_label_text_color": "#4f5f6f", "axis_line_color": "#b8c2cc",
                 "major_tick_line_color": "#b8c2cc", "minor_tick_line_color": None},
        "Grid": {"grid_line_color": "#eef1f4"},
        "Line": {"line_width": 2.5},
        "Scatter": {"size": 8},
        "Legend": {"label_text_font_size": "12px", "background_fill_alpha": 0.85, "border_line_color": "#e2e6ea",
                   "location": "top_right", "click_policy": "hide"},
        # Tabs is the app's root: without this every stretch_width plot inside it is squeezed to a sliver.
        # A long row of tab titles wraps: ten tabs in one line once made the whole page wider than the screen.
        # Its tabs share one grid column: one tab that cannot shrink (three 320 px readouts in a row) made every tab run past
        # the right edge of a narrower window.
        "Row": {"stylesheets": [":host { min-width: 0; } .bk-Div, .bk-Figure, .bk-DataTable { flex-shrink: 1; min-width: 0; }"]},
        "Tabs": {"sizing_mode": "stretch_width",
                 "stylesheets": [":host { min-width: 0; } :host(.bk-above), :host(.bk-below) { grid-template-columns: minmax(0, 1fr); } .bk-header { flex-wrap: wrap; overflow: visible; max-width: 100%; }"]},
    }
})


# -- data and models -----------------------------------------------------------

DATA = {"train": ("Training data", "circle"), "validation": ("Validation data", "circle"), "test": ("Test data", "diamond"), "data": ("Data", "circle")}
# Up to so many dots on a plot: their size, their opacity, a white rim. Few dots are large; thousands stay readable as a cloud.
DOTS = ((100, 11, 0.9, True), (500, 9, 0.8, True), (2_000, 7, 0.65, False), (8_000, 6, 0.45, False), (20_000, 5, 0.3, False), (float("inf"), 3, 0.15, False))


def _count(renderer) -> int:
    return max((len(values) for values in renderer.data_source.data.values()), default=0)


def _dots(plot) -> list:
    return [r for r in plot.renderers if r.name in DATA]


def _refit(plot) -> None:
    """Size the dots by how many there are, put a line over a cloud of dots and few dots over a line, and count them in the legend."""
    dots = _dots(plot)
    total = sum(_count(r) for r in dots if r.visible)
    size, alpha, rim = next(look[1:] for look in DOTS if total <= look[0])
    for r in dots:
        if "own size" not in r.tags:
            r.glyph.update(size=size + (3 if r.glyph.marker == "diamond" else 0), fill_alpha=alpha, line_color="white" if rim else None)
        r.level = "guide" if total <= 100 else "glyph"
    for r in plot.renderers:
        if r.name == "model":
            r.level = "glyph" if total <= 100 else "guide"
    for item in plot.legend[0].items if plot.legend else []:
        if str(item.name or "").startswith("data:"):
            sources = {id(r.data_source): _count(r) for r in item.renderers}
            item.label = {"value": f"{item.name[5:]} ({sum(sources.values())})"}
        elif str(item.name or "").startswith("class:"):  # a class shows the look of its first dot
            field, _, factor = item.name[6:].partition(":")
            rows = [str(v) for v in item.renderers[0].data_source.data.get(field, [])]
            item.visible = factor in rows
            item.index = rows.index(factor) if item.visible else None


def _in_legend(plot, name: str, label: str, renderer) -> None:
    """One entry for each kind of dot or line, above the plot: inside, the legend covers the end of the record."""
    if not plot.legend:
        plot.add_layout(Legend(orientation="horizontal", location="left", border_line_color=None, padding=0, margin=4, spacing=16, click_policy="hide"), "above")
    legend = plot.legend[0]
    item = next((i for i in legend.items if i.name == name), None)
    if item is None:
        legend.items.append(LegendItem(label=label, renderers=[renderer], name=name))
    elif renderer not in item.renderers and not name.startswith("class:"):
        item.renderers.append(renderer)


def _axis(plot, side: str, column: str) -> str:
    axes = plot.below if side == "x" else plot.left
    return next((a.axis_label for a in axes if getattr(a, "axis_label", None)), None) or column


def draw_points(plot, source, x: str, y: str, role: str = "data", label: str | None = None, **look):
    """Every sample as a dot, never joined, in the colour of what it is for: "train", "validation", "test", or "data" when there is no split.

    Size and opacity follow the number of dots and change with the source; the legend counts them; hovering a dot says what it is.
    To colour by class: `color=factor_cmap("label", PALETTE, factors)`; the legend names the classes, and triangles tell the data kept back."""
    role = role if role in DATA else "data"
    (name, marker), classes = DATA[role], getattr(look.get("color"), "transform", None)
    source = source if isinstance(source, ColumnDataSource) else ColumnDataSource(dict(source))
    if classes is not None and role in ("validation", "test"):
        marker = "triangle"
    look = {key: value for key, value in look.items() if not key.startswith("legend_")}
    renderer = plot.scatter(x, y, source=source, **{"color": COLORS[role], "marker": marker, **look})
    renderer.name, renderer.tags = role, ["own size"] if "size" in look else []
    shown = renderer
    for factor in getattr(classes, "factors", None) or []:
        _in_legend(plot, f"class:{look['color'].field}:{factor}", str(factor), renderer)
    if classes is not None:  # colour means the class, so the entry of the split shows its shape in grey
        shown = plot.scatter(value(float("nan")), value(float("nan")), source=source, color="#4b5563", marker=marker, size=9)
        shown.on_change("visible", lambda attr, old, new: renderer.update(visible=new))
    _in_legend(plot, f"data:{label or name}", label or name, shown)
    plot.add_tools(HoverTool(renderers=[renderer], visible=False, tooltips=[
        ("", label or name), (_axis(plot, "x", x), "@{%s}{0.[0000]}" % x), (_axis(plot, "y", y), "@{%s}{0.[0000]}" % y)]))
    source.on_change("data", lambda attr, old, new: _refit(plot))
    _refit(plot)
    return renderer


def draw_model(plot, source, x: str, y: str, label: str = "Model", variable: int = 0, **look):
    """What the model found, as a thick line in a colour no data has. `variable`: 0, 1, 2... when a plot shows several."""
    source = source if isinstance(source, ColumnDataSource) else ColumnDataSource(dict(source))
    renderer = plot.line(x, y, source=source, **{"line_color": MODEL_COLORS[variable % len(MODEL_COLORS)], "line_width": 3.2, **look})
    renderer.name = "model"
    _in_legend(plot, f"model:{label}", label, renderer)
    plot.add_tools(HoverTool(renderers=[renderer], visible=False, tooltips=[
        ("", label), (_axis(plot, "x", x), "@{%s}{0.[0000]}" % x), (_axis(plot, "y", y), "@{%s}{0.[0000]}" % y)]))
    _refit(plot)
    return renderer


def layer_switches(**layers) -> CheckboxButtonGroup:
    """Buttons that show and hide parts of a plot: `layer_switches(x1=[...], x2=[...], Data=[...], Model=[...])`, each a list of
    renderers. One that is in several lists shows only while all of them are on."""
    names = list(layers)
    switches = CheckboxButtonGroup(labels=[name.replace("_", " ") for name in names], active=list(range(len(names))), align="center")

    def show(attr, old, new):
        for renderer in {id(r): r for group in layers.values() for r in group}.values():
            renderer.visible = all(i in switches.active for i, name in enumerate(names) if renderer in layers[name])

    switches.on_change("active", show)
    return switches


# -- the tab as one control panel beside its plots --------------------------------

def _flat(items) -> list:
    return [part for item in items for part in (_flat(item) if isinstance(item, (list, tuple)) else [item]) if part is not None]


def control_panel(*groups) -> LayoutDOM:
    """All controls of a tab in one framed panel, grouped in the order they are used: `("1 Data", [select, slider])`, then
    `("2 Model", [...])`, `("3 Run", [button, status])`."""
    inner, parts = CONTROL_WIDTH - 36, []
    for group in groups:
        title, widgets = group if isinstance(group, (list, tuple)) and len(group) == 2 and isinstance(group[0], str) else ("", [group])
        if title:
            parts.append(Div(text=title.upper(), width=inner, styles={
                "font-size": "12px", "font-weight": "700", "letter-spacing": "0.06em", "color": "#2c3e50", "border-bottom": "1px solid #d9e0e7",
                "padding": "0 0 4px", "margin-top": "0" if not parts else "8px"}))
        for widget in _flat(widgets if isinstance(widgets, (list, tuple)) else [widgets]):
            widget.width = inner
            for child in widget.children if isinstance(widget, Row) else []:  # buttons side by side share the width
                child.sizing_mode = "stretch_width"
            parts.append(widget)
    return column(*parts, width=CONTROL_WIDTH, stylesheets=[":host { flex: none; box-sizing: border-box; }"], styles={
        "background": "#f5f8fb", "border": "1px solid #dbe3ea", "border-radius": "10px", "padding": "12px 12px 14px"})


def _fill(part, height: int):
    """Let a plot, or a column with a plot in it, take the space it is given. A picture with a shape of its own keeps it."""
    if isinstance(part, Plot):
        if part.aspect_ratio is not None:
            return part
        part.min_height, part.sizing_mode = max(height, part.height if part.height not in (None, 600) else 0), "stretch_both"
    elif getattr(part, "children", None) and not isinstance(part, Row):
        for child in part.children:
            if isinstance(child, Plot):
                _fill(child, height - 60)
            elif child.sizing_mode is None and child.width is None and child.align != "center":
                child.sizing_mode = "stretch_width"
        part.sizing_mode = "stretch_both"
    elif part.width is None:
        part.sizing_mode = "stretch_width"
    return part


def _below(part):
    if isinstance(part, (list, tuple)):
        return row(*[_below(child) for child in part if child is not None], sizing_mode="stretch_width", spacing=16)
    if isinstance(part, Plot) and part.aspect_ratio is None:
        part.height = part.height if part.height not in (None, 600) else DIAGNOSTIC_HEIGHT
    if getattr(part, "aspect_ratio", None) is not None:
        part.align = "center"
    elif part.sizing_mode is None and part.align != "center":
        part.width, part.sizing_mode = None if isinstance(part, Plot) else part.width, "stretch_width"
    return part


def tab_layout(panel, main, *below, intro: str = "") -> LayoutDOM:
    """A tab that fills the screen of a laptop or a larger one: the control panel at the left, the main plot beside it at the same
    height, and under both, over the whole width, what comes next. `main` is a plot, a column (a plot and its switches) or a list of
    plots side by side; each item of `below` is a plot, a table, a Div, or a list of plots that share a row."""
    plots = [_fill(plot, MAIN_HEIGHT) for plot in main] if isinstance(main, (list, tuple)) else [_fill(main, MAIN_HEIGHT)]
    top = row(panel, *plots, sizing_mode="stretch_width", spacing=16)
    parts = [Div(text=intro, sizing_mode="stretch_width", styles={"font-size": "15px", "color": "#4f5f6f"})] if intro else []
    return column(*parts, top, *[_below(part) for part in below if part is not None], sizing_mode="stretch_width", spacing=12)


def section_label(text: str) -> Div:
    """A small uppercase heading between rows of a tab, e.g. section_label("Residual analysis")."""
    return Div(text=f"<b>{text.upper()}</b>", styles={"color": "#2c3e50", "font-size": "13px", "letter-spacing": "0.06em",
                                                    "margin": "18px 0 4px"})


def status_div(text: str = "") -> Div:
    """A status line under the controls; set .text with ok(...) or error(...)."""
    return Div(text=text, styles={"font-size": "13px", "color": "#4f5f6f", "padding": "4px 0"})


def _status(color: str, mark: str, target, message) -> str:
    text = f"<span style='color:{color}'>{mark}{target if message is None else message}</span>"
    if message is not None:  # ok(status, "Fitted") also sets the status line it is given
        target.text = text
    return text


def ok(target, message: str | None = None) -> str:
    """Green status text: `status.text = ok("Fitted")`, or `ok(status, "Fitted")`."""
    return _status("#247008", "", target, message)


def error(target, message: str | None = None) -> str:
    """Red status text with a warning sign: `status.text = error("n must be positive")`, or `error(status, "...")`."""
    return _status("#c0392b", "&#9888; ", target, message)
