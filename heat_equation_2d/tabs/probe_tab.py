"""Probe tab: temperature over time at a clicked node, per plate."""

from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, TextInput
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, error

TAB = {"title": "Probe", "order": 3}


def probe_tab_layout(engine, storage):
    """Build the probe tab; returns (layout, actions)."""
    status = status_div()
    point = TextInput(title="Probe point (click on plate, or i,j)", value="centre")
    clear = Button(label="Clear probe", button_type="warning")
    series_src = ColumnDataSource({"time": [0.0], "stable": [0.0], "unstable": [0.0]})
    alt_src = ColumnDataSource({"time": [0.0], "alternation": [0.0]})

    fig = figure(sizing_mode="stretch_width", height=MAIN_HEIGHT, title="Probe temperature over time",
                 x_axis_label="time (s)", y_axis_label="temperature (K)")
    fig.line(x="time", y="stable", source=series_src, color="#1f77b4", legend_label="stable")
    fig.line(x="time", y="unstable", source=series_src, color="#d62728", legend_label="unstable")
    fig_alt = figure(sizing_mode="stretch_width", height=DIAGNOSTIC_HEIGHT,
                     title="Neighbour sign alternation (unstable)",
                     x_axis_label="time (s)", y_axis_label="alternation")
    fig_alt.line(x="time", y="alternation", source=alt_src, color="#d62728")

    def _parse():
        text = point.value.strip().lower()
        if text == "centre" or text == "center":
            c = (engine.N - 1) // 2
            return c, c
        parts = [p.strip() for p in text.split(",")]
        if len(parts) != 2:
            raise ValueError("probe point must be 'centre' or 'i,j'")
        return int(parts[0]), int(parts[1])

    def refresh():
        if engine.stable is None:
            return
        data = engine.probe()
        st = data["stable"]
        un = data["unstable"]
        n = min(len(st), len(un))
        series_src.data = {"time": [float(t) for t, _ in st[:n]],
                           "stable": [float(v) for _, v in st[:n]],
                           "unstable": [float(v) for _, v in un[:n]]}
        alt = data["alternation"]
        alt_src.data = {"time": [float(t) for t, _ in alt],
                        "alternation": [float(a) for _, a in alt]}

    def on_point(attr, old, new):
        try:
            i, j = _parse()
            engine.set_probe(i, j)
            refresh()
            status.text = "Probe set."
        except (ValueError, IndexError) as exc:
            status.text = error(str(exc))

    def do_clear():
        engine.clear_probe()
        series_src.data = {"time": [0.0], "stable": [0.0], "unstable": [0.0]}
        alt_src.data = {"time": [0.0], "alternation": [0.0]}
        status.text = "Probe cleared."

    def on_click_plate(event):
        try:
            engine.set_probe(int(round(event.x)), int(round(event.y)))
            refresh()
            point.value = f"{int(round(event.x))},{int(round(event.y))}"
        except ValueError as exc:
            status.text = error(str(exc))

    point.on_change("value", on_point)
    clear.on_click(do_clear)

    # Default probe at the centre so both series draw on open.
    try:
        engine.ensure_setup()
        c = (engine.N - 1) // 2
        engine.set_probe(c, c)
        engine.run_steps(50)
        refresh()
    except ValueError as exc:
        status.text = error(str(exc))

    intro = Div(text="<p>Set a probe point, then watch its temperature over time.</p>")
    layout = row(
        column(intro, section_label("Probe"), point, clear, status, width=CONTROL_WIDTH + 20),
        column(fig, section_label("Diagnostic"), fig_alt, sizing_mode="stretch_width"),
        sizing_mode="stretch_width")
    actions = {"clear_probe": do_clear, "refresh": refresh}
    return layout, actions
