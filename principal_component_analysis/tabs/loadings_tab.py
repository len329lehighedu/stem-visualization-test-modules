"""Loadings tab: loadings bars and the biplot with per-row hover values."""
import numpy as np
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Div, FactorRange, HoverTool, Legend, LegendItem, Select
from bokeh.palettes import Category10_10, Viridis256
from bokeh.plotting import figure
from bokeh.transform import factor_cmap, linear_cmap

from engine.formatting import columns_used_text
from module_theme import control_panel, draw_points, error, ok, status_div, tab_layout

TAB = {"order": 20, "title": "Loadings"}
NO_COLOUR = "none"
MAX_FACTORS = 10
ARROW_PALETTE = Category10_10


def _is_numeric(series) -> bool:
    """True when the column holds numbers (not categories)."""
    return series.dtype.kind in "iuf"


def loadings_tab_layout(engine, storage):
    """Build the Loadings tab and return (layout, actions)."""
    component = Select(title="Component to inspect", value="1", options=["1"])
    comp_x = Select(title="Biplot x-axis component", value="1", options=["1"])
    comp_y = Select(title="Biplot y-axis component", value="2", options=["1", "2"])
    colour = Select(title="Colour points by", value=NO_COLOUR, options=[NO_COLOUR])
    status = status_div()
    used = Div(text="")

    bar_src = ColumnDataSource(dict(var=[], value=[]))
    bar = figure(title="Loadings of the chosen component", x_range=FactorRange(), sizing_mode="stretch_width",
                 height=380, tools="hover,reset")
    bar.vbar(x="var", top="value", width=0.6, source=bar_src, color="#4477aa")
    bar.yaxis.axis_label = "loading (weight)"
    bar.xaxis.axis_label = "variable"

    arrow_src = ColumnDataSource(dict(x0=[], y0=[], x1=[], y1=[], name=[], colour=[]))
    score_src = ColumnDataSource(dict(x=[], y=[], label=[], row=[], colour_value=[]))
    hover_src = ColumnDataSource(dict(x=[], y=[], label=[], row=[], values=[], scores=[]))
    biplot = figure(title="Biplot: row scores and variable arrows", sizing_mode="stretch_width", height=460,
                    tools="pan,wheel_zoom,reset")
    points = biplot.scatter(x="x", y="y", source=score_src, size=8, fill_alpha=0.85, line_color=None,
                            color="#4477aa")
    # One arrow glyph per variable pair is not needed: a single segment glyph reads its colour per row,
    # so each arrow keeps its own colour and matches its legend entry.
    arrows = biplot.segment(x0="x0", y0="y0", x1="x1", y1="y1", source=arrow_src, line_width=2,
                            color="colour")
    # Arrow names go in a legend, one entry per variable, in the arrow's own colour.
    # Each entry's renderers list holds only the arrow glyph; the index picks that variable's row.
    arrow_legend = Legend(orientation="horizontal", location="top_left", border_line_color=None)
    biplot.add_layout(arrow_legend, "above")
    biplot.scatter(x="x", y="y", source=hover_src, size=14, fill_alpha=0, line_color=None)
    hover = HoverTool(
        tooltips=[("row", "@row"), ("group", "@label"), ("original values", "@values"), ("scores", "@scores")],
        renderers=[biplot.renderers[-1]],
    )
    biplot.add_tools(hover)
    biplot.xaxis.axis_label = "score on component 1"
    biplot.yaxis.axis_label = "score on component 2"

    def apply_colour(labels, numeric):
        """Map the colour column to the point fill; the fit is never touched."""
        if colour.value == NO_COLOUR:
            points.glyph.fill_color = "#4477aa"
            return
        if numeric:
            mapper = linear_cmap("colour_value", Viridis256, float(np.nanmin(labels)), float(np.nanmax(labels)))
            points.glyph.fill_color = mapper
            points.glyph.line_color = None
        else:
            factors = sorted(set(str(v) for v in labels))[:MAX_FACTORS]
            palette = Category10_10[:max(len(factors), 3)]
            points.glyph.fill_color = factor_cmap("colour_value", palette, factors)
            points.glyph.line_color = None

    def refresh():
        run = storage.get("fit")
        if run is None:
            status.text = error("Run an analysis on the Data tab first.")
            bar_src.data = dict(var=[], value=[])
            arrow_src.data = dict(x0=[], y0=[], x1=[], y1=[], name=[], colour=[])
            score_src.data = dict(x=[], y=[], label=[], row=[], colour_value=[])
            return
        p = run["p"]
        opts = [str(i) for i in range(1, p + 1)]
        for sel in (component, comp_x, comp_y):
            sel.options = opts
        if int(comp_x.value) == int(comp_y.value):
            comp_y.value = str(1 + (int(comp_x.value) % p))
        frame = storage["frame"]
        colour.options = [NO_COLOUR] + list(frame.columns)
        cols = run["columns"]
        k = int(component.value)
        load = engine.loadings_for(run, k)
        bar.x_range.factors = cols
        bar_src.data = dict(var=cols, value=[float(v) for v in load])
        bar.title.text = f"Loadings of component {k}"
        cx, cy = int(comp_x.value), int(comp_y.value)
        used.text = columns_used_text(cols)
        scores = run["scores"]
        labels = _labels(frame, run, colour.value)
        numeric = colour.value != NO_COLOUR and colour.value in frame.columns and _is_numeric(frame[colour.value])
        colour_values = _colour_values(frame, run, colour.value, numeric)
        score_src.data = dict(x=scores[:, cx - 1], y=scores[:, cy - 1], label=labels,
                              row=[str(r) for r in run["row_index"]], colour_value=colour_values)
        apply_colour(colour_values, numeric)
        hover_src.data = dict(
            x=scores[:, cx - 1], y=scores[:, cy - 1], label=labels,
            row=[str(r) for r in run["row_index"]],
            values=[", ".join(f"{c}={v:.4g}" for c, v in zip(cols, run["X"][i])) for i in range(len(run["X"]))],
            scores=[f"PC{cx}={scores[i, cx - 1]:.3f}, PC{cy}={scores[i, cy - 1]:.3f}" for i in range(len(run["X"]))],
        )
        biplot.xaxis.axis_label = f"score on component {cx}"
        biplot.yaxis.axis_label = f"score on component {cy}"
        scale = np.max(np.abs(scores[:, [cx - 1, cy - 1]])) if scores.size else 1.0
        L = run["loadings"][[cx - 1, cy - 1]].T * scale * 0.9
        arrow_colours = [ARROW_PALETTE[i % len(ARROW_PALETTE)] for i in range(len(cols))]
        arrow_src.data = dict(x0=np.zeros(len(cols)), y0=np.zeros(len(cols)), x1=L[:, 0], y1=L[:, 1],
                              name=cols, colour=arrow_colours)
        # One legend entry per arrow: the variable name, drawn in that arrow's own colour.
        arrow_legend.items = [LegendItem(label=name, renderers=[arrows], index=i)
                              for i, name in enumerate(cols)]
        status.text = ok("Showing component " + str(k) + ".")

    def _labels(df, run, colour_col):
        rows = run["row_index"]
        if colour_col in (None, NO_COLOUR) or colour_col not in df.columns:
            return np.array(["row"] * len(rows))
        return df[colour_col].astype(str).to_numpy()[rows]

    def _colour_values(df, run, colour_col, numeric):
        """Per-row colour values: floats for numeric columns, strings for the rest."""
        rows = run["row_index"]
        if colour_col in (None, NO_COLOUR) or colour_col not in df.columns:
            return [0.0] * len(rows) if numeric else ["row"] * len(rows)
        if numeric:
            return [float(v) if v == v else 0.0 for v in df[colour_col].to_numpy()[rows]]
        return [str(v) for v in df[colour_col].to_numpy()[rows]]

    component.on_change("value", lambda attr, old, new: refresh())
    comp_x.on_change("value", lambda attr, old, new: refresh())
    comp_y.on_change("value", lambda attr, old, new: refresh())
    colour.on_change("value", lambda attr, old, new: refresh())
    refresh()

    panel = control_panel(("Component", [component]), ("Plot axes", [comp_x, comp_y]), ("Display", [colour, status]))
    main = column(used, bar, biplot, sizing_mode="stretch_width")
    layout = tab_layout(panel, main, intro="Click a component to see its loadings as bars: each bar is how much one variable pushes that component. The biplot puts the scores of two components as points with an arrow per variable; the arrow names are listed in the legend, each in its arrow's colour. Colour the points by any column; the colour never changes the fit. Hover a point to see that row's original values and scores.")
    return layout, {"refresh": refresh}
