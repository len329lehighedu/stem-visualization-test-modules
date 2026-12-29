"""Compare splits tab: predicted against measured for each split."""
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Button, Select, Span
from bokeh.plotting import figure

from module_theme import (control_panel, draw_points, ok, error, status_div,
                          tab_layout, COLORS)
from engine.metrics import DISPLAY_CAP, plot_sample

TAB = {"title": "Compare splits", "order": 3}
SPLITS = ("train", "validation", "test")


def compare_tab_layout(engine, storage):
    """Build the parity plots. Returns (layout, actions)."""
    show = Select(title="Show split", value="all",
                  options=[("all", "all splits")] + [(s, s) for s in SPLITS])
    run_btn = Button(label="Refresh from last run", button_type="primary")
    status = status_div()
    sources = {s: ColumnDataSource({"x": [], "y": []}) for s in SPLITS}
    figs = {}
    for name in SPLITS:
        fig = figure(title=f"{name.capitalize()}: predicted against measured",
                     sizing_mode="stretch_width", height=420, x_axis_label="measured C2y (% yield)",
                     y_axis_label="predicted C2y (% yield)")
        draw_points(fig, sources[name], "x", "y", name)
        fig.add_layout(Span(location=0, dimension="width", line_dash="dashed",
                            line_color="grey"))
        figs[name] = fig

    def refresh():
        run = storage.get("run")
        if run is None:
            status.text = error("Train a forest first.")
            return
        split = run["split"]
        for name in SPLITS:
            idx_all = split[name]
            y = run["fit"]["targets"][name]
            p = run["fit"]["predictions"][name]
            pick = plot_sample(len(idx_all), run["seed"])
            visible = show.value in ("all", name)
            sources[name].data = {"x": y[pick] if visible else [],
                                  "y": p[pick] if visible else []}
            figs[name].title.text = (f"{name.capitalize()}: showing {len(pick)} of "
                                     f"{len(idx_all)} rows (scores use all rows)")
        status.text = ok(f"Plots from run with {len(split['test'])} test rows; "
                         f"subsample cap {DISPLAY_CAP} applies only to splits larger than {DISPLAY_CAP}.")

    show.on_change("value", lambda attr, old, new: refresh())
    run_btn.on_click(refresh)
    refresh()
    panel = control_panel(("View", [show]), ("Run", [run_btn, status]))
    main = column(figs["train"], figs["validation"], figs["test"], sizing_mode="stretch_width")
    layout = tab_layout(panel, main,
                        intro="Each dot is one experiment. A split larger than 5,000 rows is drawn as a random subsample of 5,000; smaller splits show every row. The shown count is stated on each plot.")
    return layout, {"refresh": refresh}
