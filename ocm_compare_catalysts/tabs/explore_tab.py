"""Explore tab: filter, scatter with marginal histograms, correlation heatmap, and a Compare block."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import (ColumnDataSource, Select, Slider, Button, Div, DataTable, TableColumn,
                          NumberFormatter, BasicTicker)
from bokeh.plotting import figure

from engine.data_io import filter_explore
from engine.compare import catalyst_options, validate_pair, compare_pair, range_warnings
from engine.features import TARGETS
from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, COLORS, section_label
from ._helpers import status_div, set_status

DISPLAY_LIMIT = 5000
COMPARE_COLORS = ["#2b6cb0", "#c05621"]
# Defaults chosen so the overlay and table fill as soon as the tab opens.
DEFAULT_CATALYST_A = None
DEFAULT_CATALYST_B = None
# Maximum number of x-axis ticks on the scatter so labels never collide.
SCATTER_X_TICKS = 5


def _numeric_columns(frame):
    return [c for c in frame.columns if c != "Name"]


def _default_pair(frame, names, x):
    """Pick the first two catalysts whose x-condition ranges overlap; fall back to the first two names."""
    if len(names) < 2:
        return ("", "")
    for i, a in enumerate(names):
        sub_a = frame[frame["Name"] == a][x]
        if len(sub_a) == 0:
            continue
        for b in names[i + 1:]:
            sub_b = frame[frame["Name"] == b][x]
            if len(sub_b) == 0:
                continue
            lo = max(sub_a.min(), sub_b.min())
            hi = min(sub_a.max(), sub_b.max())
            if hi > lo:
                return (a, b)
    return (names[0], names[1])


def explore_tab_layout(frame, storage):
    """Build the Explore tab with filter, scatter, correlation heatmap and Compare."""
    cols = _numeric_columns(frame)
    ch4_min = Slider(start=0, end=float(frame["CH4_conv"].max()), value=0, step=0.5,
                     title="Minimum CH4 conversion (%)", width=CONTROL_WIDTH)
    t_lo, t_hi = float(frame["Temp"].min()), float(frame["Temp"].max())
    temp = Slider(start=t_lo, end=t_hi, value=t_lo, step=1, title="Temp min (C)", width=CONTROL_WIDTH)
    temp_hi = Slider(start=t_lo, end=t_hi, value=t_hi, step=1, title="Temp max (C)", width=CONTROL_WIDTH)
    sx = Select(title="X column", value="CH4_conv", options=cols, width=CONTROL_WIDTH)
    sy = Select(title="Y column", value="C2y", options=cols, width=CONTROL_WIDTH)
    status = status_div("")

    scat_src = ColumnDataSource(data=dict(x=[], y=[]))
    scat = figure(height=DIAGNOSTIC_HEIGHT + 140, sizing_mode="stretch_width", title="Scatter",
                  tools="pan,wheel_zoom,reset,save")
    scat.scatter("x", "y", source=scat_src, size=4, alpha=0.5, color="#2b6cb0")
    # Few, rotated, smaller ticks so the x-axis numbers stay readable.
    scat.xaxis.ticker = BasicTicker(desired_num_ticks=SCATTER_X_TICKS)
    scat.xaxis.major_label_orientation = 0.6
    scat.xaxis.major_label_text_font_size = "10px"
    top_src = ColumnDataSource(data=dict(left=[], right=[], top=[]))
    right_src = ColumnDataSource(data=dict(bottom=[], top=[], right=[]))
    top_h = figure(height=140, sizing_mode="stretch_width", tools="")
    top_h.quad(left="left", right="right", bottom=0, top="top", source=top_src,
               color="#90cdf4")
    right_h = figure(height=DIAGNOSTIC_HEIGHT + 140, width=140, tools="")
    right_h.quad(bottom="bottom", top="top", left=0, right="right", source=right_src,
                 color="#90cdf4")
    heat_src = ColumnDataSource(data=dict(x=[], y=[], r=[], color=[]))
    heat = figure(height=DIAGNOSTIC_HEIGHT + 140, sizing_mode="stretch_width", title="Correlation heatmap",
                  x_range=cols, y_range=list(reversed(cols)), tools="hover,save",
                  tooltips=[("pair", "@x / @y"), ("r", "@r{0.00}")])
    heat.rect(x="x", y="y", width=1, height=1, source=heat_src, fill_color="color",
              line_color=None)
    heat.xaxis.major_label_orientation = 0.8

    # ---- Compare block -------------------------------------------------------
    names = catalyst_options(frame)
    def_a, def_b = _default_pair(frame, names, "Temp")
    cmp_a = Select(title="Catalyst A", value=def_a, options=[""] + names, width=CONTROL_WIDTH)
    cmp_b = Select(title="Catalyst B", value=def_b, options=[""] + names, width=CONTROL_WIDTH)
    cmp_y = Select(title="Y quantity", value="C2y", options=cols, width=CONTROL_WIDTH)
    cmp_x = Select(title="X condition", value="Temp", options=cols, width=CONTROL_WIDTH)
    cmp_button = Button(label="Compare", button_type="primary", width=CONTROL_WIDTH)
    cmp_message = status_div("")
    cmp_warn = Div(text="", styles={"color": "#8a5a00", "font-size": "13px"})
    cmp_src = ColumnDataSource(data=dict(x=[], y=[], series=[], color=[]))
    cmp_fig = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Compare catalysts",
                     tools="pan,wheel_zoom,reset,save")
    cmp_fig.scatter("x", "y", source=cmp_src, size=6, alpha=0.6, color="color",
                    legend_field="series")
    stats_table = DataTable(
        source=ColumnDataSource(data=dict(measure=[], catalyst_a=[], catalyst_b=[])),
        columns=[
            TableColumn(field="measure", title="Measure"),
            TableColumn(field="catalyst_a", title="Catalyst A",
                        formatter=NumberFormatter(format="0.000")),
            TableColumn(field="catalyst_b", title="Catalyst B",
                        formatter=NumberFormatter(format="0.000")),
        ],
        sizing_mode="stretch_width", height=DIAGNOSTIC_HEIGHT, index_position=None)

    def refresh_options():
        opts = [""] + catalyst_options(frame)
        cmp_a.options = opts
        cmp_b.options = opts

    def compare():
        name_a, name_b = cmp_a.value, cmp_b.value
        problem = validate_pair(name_a, name_b, catalyst_options(frame))
        if problem:
            set_status(cmp_message, problem, ok=False)
            cmp_warn.text = ""
            cmp_src.data = dict(x=[], y=[], series=[], color=[])
            stats_table.source.data = dict(measure=[], catalyst_a=[], catalyst_b=[])
            return
        y, x = cmp_y.value, cmp_x.value
        res = compare_pair(frame, name_a, name_b, y, x)
        warnings = range_warnings(frame, name_a, name_b, x)
        cmp_warn.text = "<br>".join(f"&#9888; {w}" for w in warnings)
        set_status(cmp_message, f"Comparing {name_a} and {name_b}.")
        xs, ys, series, colors = [], [], [], []
        for label, color in zip(("A", "B"), COMPARE_COLORS):
            ov = res["overlay"][label]
            xs += ov["x"]
            ys += ov["y"]
            series += [ov["name"]] * len(ov["x"])
            colors += [color] * len(ov["x"])
        cmp_src.data = dict(x=xs, y=ys, series=series, color=colors)
        cmp_fig.xaxis.axis_label = x
        cmp_fig.yaxis.axis_label = y
        sa, sb = res["stats"]["A"], res["stats"]["B"]
        stats_table.source.data = dict(
            measure=["n experiments", "best C2 yield", "mean C2 yield",
                     "temperature min", "temperature max"],
            catalyst_a=[float(sa["n"]), sa["best_c2"], sa["mean_c2"],
                        sa["temp_min"], sa["temp_max"]],
            catalyst_b=[float(sb["n"]), sb["best_c2"], sb["mean_c2"],
                        sb["temp_min"], sb["temp_max"]],
        )

    def refresh():
        lo, hi = float(temp.value), float(temp_hi.value)
        try:
            sub = filter_explore(frame, float(ch4_min.value), lo, hi)
        except ValueError as exc:
            set_status(status, str(exc), ok=False)
            return
        set_status(status, f"{len(sub)} experiments match the filter.")
        shown = sub.sample(DISPLAY_LIMIT, random_state=0) if len(sub) > DISPLAY_LIMIT else sub
        scat_src.data = dict(x=shown[sx.value].values, y=shown[sy.value].values)
        scat.xaxis.axis_label = sx.value
        scat.yaxis.axis_label = sy.value
        top_c, top_e = _hist(sub[sx.value].values)
        top_src.data = dict(left=top_e[:-1], right=top_e[1:], top=top_c)
        right_c, right_e = _hist(sub[sy.value].values)
        right_src.data = dict(bottom=right_e[:-1], top=right_e[1:], right=right_c)
        corr = sub[cols].corr().fillna(0.0)
        xs_h, ys_h, rs, colors = [], [], [], []
        for a in cols:
            for b in cols:
                r = float(corr.loc[a, b])
                xs_h.append(a)
                ys_h.append(b)
                rs.append(r)
                colors.append(_color(r))
        heat_src.data = dict(x=xs_h, y=ys_h, r=rs, color=colors)

    def _hist(values, bins=30):
        counts, edges = np.histogram(values, bins=bins)
        return counts.tolist(), edges.tolist()

    def _color(r):
        r = max(-1.0, min(1.0, r))
        if r >= 0:
            return f"rgba(43,108,176,{r:.2f})"
        return f"rgba(192,86,33,{-r:.2f})"

    for w in (ch4_min, temp, temp_hi, sx, sy):
        w.on_change("value", lambda attr, old, new: refresh())
    cmp_button.on_click(lambda: compare())
    controls = column(ch4_min, temp, temp_hi, sx, sy, status, width=CONTROL_WIDTH + 20)
    compare_controls = column(section_label("Compare catalysts"), cmp_a, cmp_b, cmp_y, cmp_x,
                              cmp_button, cmp_message, cmp_warn, width=CONTROL_WIDTH + 20)
    layout = row(
        column(controls, compare_controls, width=CONTROL_WIDTH + 20),
        column(
            row(column(top_h, row(scat, right_h), sizing_mode="stretch_width")),
            cmp_fig,
            section_label("Side-by-side statistics"),
            stats_table,
            row(heat, sizing_mode="stretch_width"),
            sizing_mode="stretch_width"),
        sizing_mode="stretch_width")
    refresh()
    compare()
    return layout, {"refresh": refresh_options, "compare": compare, "explore_refresh": refresh}
