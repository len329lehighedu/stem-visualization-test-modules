"""Boundary tab: decision boundary, misclassified test points and a click query."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Select, Slider
from bokeh.plotting import figure

TAB = {"id": "boundary", "title": "Boundary", "order": 1}

GUESS_TEXT = {
    "smoother": "You guessed smoother. Drag k up to check: large k gives a smooth boundary.",
    "jagged": "You guessed jagged. Drag k down to 1 to see the jagged boundary.",
}

# Neutral region shading, so the model is never drawn in a data colour.
REGION_PALETTE = ["#e6e6e6", "#d9cbb3"]


def _ok(text):
    return f"<p>{text}</p>"


def _err(text):
    return f"<p style='color:#b00020'><b>Error:</b> {text}</p>"


def boundary_tab_layout(engine, storage):
    """Build the Boundary tab; returns (layout, actions)."""
    state = storage.setdefault("settings", {"layout": "moons", "label_noise": 0.1, "n_train": 100, "resample_counter": 0})
    k_slider = Slider(start=1, end=99, value=5, step=1, title="k (neighbours)")
    guess = Select(title="Guess before moving k: smoother or more jagged?", value="smoother",
                   options=[("smoother", "smoother"), ("jagged", "jagged")])
    click_btn = Button(label="Click a point to query", button_type="primary")
    status = Div(text="")
    reveal = Div(text=GUESS_TEXT["smoother"])
    note = Div(text="<p>Training predictions include each training point as its own neighbour, so training error at k=1 is 0. Test points are fresh and labelled cleanly.</p>")

    grid_src = ColumnDataSource(data=dict(image=[np.zeros((1, 1))], x=[0], y=[0], dw=[1], dh=[1]))
    train_src = ColumnDataSource(data=dict(x1=[], x2=[], label=[]))
    test_src = ColumnDataSource(data=dict(x1=[], x2=[], label=[]))
    miss_src = ColumnDataSource(data=dict(x1=[], x2=[]))
    query_src = ColumnDataSource(data=dict(x1=[], x2=[]))
    nb_src = ColumnDataSource(data=dict(x1=[], x2=[]))
    nb_all_src = ColumnDataSource(data=dict(x1=[], x2=[], label=[]))
    # The point the user last tapped on the boundary plot; None until the first tap.
    tap_point = {"point": None}

    boundary_plot = figure(title="Decision boundary", x_axis_label="x1", y_axis_label="x2",
                           sizing_mode="stretch_width", height=460, tools="pan,wheel_zoom,reset,tap")
    boundary_plot.image(image="image", x="x", y="y", dw="dw", dh="dh", source=grid_src,
                        palette=REGION_PALETTE, level="image", alpha=0.6)
    boundary_plot.circle("x1", "x2", source=train_src, size=9, color="#1f77b4", legend_label="training (circles)")
    boundary_plot.triangle("x1", "x2", source=test_src, size=10, color="#2ca02c", legend_label="test (triangles)")
    boundary_plot.circle("x1", "x2", source=miss_src, size=18, fill_alpha=0, line_color="#d62728", line_width=2,
                         legend_label="misclassified test")
    boundary_plot.star("x1", "x2", source=query_src, size=16, color="black", legend_label="query")

    neighbour_plot = figure(title="Neighbours of the clicked point", x_axis_label="x1", y_axis_label="x2",
                            sizing_mode="stretch_width", height=460)
    neighbour_plot.circle("x1", "x2", source=nb_all_src, size=8, color="#bbbbbb", legend_label="training")
    neighbour_plot.circle("x1", "x2", source=nb_src, size=14, color="#ff7f0e", legend_label="k nearest")
    neighbour_plot.star("x1", "x2", source=query_src, size=16, color="black", legend_label="query")
    vote_div = Div(text="<p>Click the button, then a point is queried at the default location.</p>")

    def _sync_settings():
        return storage["settings"]

    def refresh():
        """Redraw the boundary for the current k and settings."""
        s = _sync_settings()
        k = int(k_slider.value)
        reveal.text = GUESS_TEXT.get(guess.value, "")
        try:
            run = engine.build_run(s["layout"], s["n_train"], s["label_noise"], s["resample_counter"])
            engine.validate_k(k, run["n_train"])
            xx, yy, pred = engine.boundary_grid(run, k)
            x0, x1 = float(xx.min()), float(xx.max())
            y0, y1 = float(yy.min()), float(yy.max())
            grid_src.data = dict(image=[pred.astype(float)], x=[x0], y=[y0],
                                 dw=[x1 - x0], dh=[y1 - y0])
            train_src.data = dict(x1=run["train_x"][:, 0], x2=run["train_x"][:, 1],
                                  label=[str(v) for v in run["train_y"]])
            test_src.data = dict(x1=run["test_x"][:, 0], x2=run["test_x"][:, 1],
                                 label=[str(v) for v in run["test_y"]])
            mask = engine.test_misclassified(run, k)
            miss_src.data = dict(x1=run["test_x"][mask, 0], x2=run["test_x"][mask, 1])
            nb_all_src.data = dict(x1=run["train_x"][:, 0], x2=run["train_x"][:, 1],
                                   label=[str(v) for v in run["train_y"]])
            status.text = _ok(f"Showing k={k} on {s['layout']}, n_train={run['n_train']}.")
        except ValueError as exc:
            status.text = _err(str(exc))

    def click_query(point=None):
        """Query the neighbours of a point: the tapped point, or the default test point before any tap."""
        s = _sync_settings()
        k = int(k_slider.value)
        try:
            run = engine.build_run(s["layout"], s["n_train"], s["label_noise"], s["resample_counter"])
            if point is None:
                point = tap_point["point"] if tap_point["point"] is not None else run["test_x"][0]
            point = np.asarray(point, dtype=float)
            info = engine.query(run, k, point)
            query_src.data = dict(x1=[float(point[0])], x2=[float(point[1])])
            idx = info["indices"]
            nb_src.data = dict(x1=run["train_x"][idx, 0], x2=run["train_x"][idx, 1])
            vote_div.text = _ok(
                f"k={k}: labels {list(map(int, info['labels']))}; votes class 0={info['votes'][0]}, "
                f"class 1={info['votes'][1]}; prediction {info['prediction']}.")
            status.text = _ok("Query updated.")
        except ValueError as exc:
            status.text = _err(str(exc))

    def on_tap(event):
        """A tap on the boundary plot queries the tapped point."""
        tap_point["point"] = (event.x, event.y)
        click_query(tap_point["point"])

    def on_k(attr, old, new):
        refresh()

    def on_guess(attr, old, new):
        reveal.text = GUESS_TEXT.get(new, "")

    k_slider.on_change("value", on_k)
    guess.on_change("value", on_guess)
    click_btn.on_click(lambda: click_query())
    boundary_plot.on_event("tap", on_tap)

    controls = column(k_slider, guess, reveal, click_btn, status, note, vote_div, sizing_mode="stretch_width")
    layout = column(Div(text="<h3>Boundary</h3><p>Drag k and see the decision boundary move.</p>"),
                    controls, boundary_plot, neighbour_plot, sizing_mode="stretch_width")
    actions = {"refresh": refresh, "click_query": click_query, "tap": on_tap}
    return layout, actions


TAB = TAB
