"""Step tab: watch Lloyd assignment and centroid updates one at a time."""
import numpy as np
from bokeh.models import ColumnDataSource, Button, SingleIntervalTicker
from bokeh.plotting import figure
from bokeh.layouts import column, row

from engine.lloyd import lloyd_steps, initial_centroids
from tabs._shared import status, set_message, prepared, CLUSTER_COLORS

TAB = {"title": "Step", "order": 3}
STEP_K = 3
STEP_SEED = 0


def _centroid_moves(init, states):
    """Distance each centroid moves at each step, shape (steps, K)."""
    prev = np.asarray(init, dtype=float)
    rows = []
    for st in states:
        rows.append(np.linalg.norm(st["centroids"] - prev, axis=1))
        prev = st["centroids"]
    return np.array(rows)


def step_tab_layout(engine, storage):
    """Build the Step tab. Returns (layout, actions)."""
    step_btn = Button(label="Next step", button_type="primary", width=300)
    reset_btn = Button(label="Reset", width=300)
    msg = status("")
    pts_src = ColumnDataSource(data={"x": [], "y": [], "c": []})
    cent_src = ColumnDataSource(data={"x": [], "y": []})
    scatter = figure(height=420, sizing_mode="stretch_width", title="Assign, then move centroids",
                     toolbar_location=None)
    scatter.scatter(x="x", y="y", color="c", size=7, alpha=0.7, source=pts_src)
    scatter.scatter(x="x", y="y", marker="cross", size=18, line_width=3,
                    color="black", source=cent_src)
    scatter.xaxis.axis_label = "x"
    scatter.yaxis.axis_label = "y"
    path_src = ColumnDataSource(data={"step": [], "c1": [], "c2": [], "c3": []})
    path = figure(height=300, sizing_mode="stretch_width", title="Centroid displacement per step",
                  toolbar_location=None)
    for i, name in enumerate(["c1", "c2", "c3"]):
        path.line(x="step", y=name, source=path_src, color=CLUSTER_COLORS[i], line_width=2,
                  legend_label=f"centroid {i + 1}")
    path.xaxis.axis_label = "step"
    path.xaxis.ticker = SingleIntervalTicker(interval=1)
    path.yaxis.axis_label = "centroid displacement"

    def _show(idx):
        """Draw the state at index idx; the states were computed once in reset."""
        states = storage["steps"]
        i = min(idx, len(states) - 1)
        st = states[i]
        X = storage["step_X"]
        moves = storage["step_moves"]
        scatter.xaxis.axis_label = storage.get("x_col") or "x"
        scatter.yaxis.axis_label = storage.get("y_col") or "y"
        pts_src.data = {"x": X[:, 0].tolist(), "y": X[:, 1].tolist(),
                        "c": [CLUSTER_COLORS[int(l) % 10] for l in st["labels"]]}
        cent_src.data = {"x": st["centroids"][:, 0].tolist(),
                         "y": st["centroids"][:, 1].tolist()}
        path_src.data = {"step": list(range(1, i + 2)),
                         "c1": moves[:i + 1, 0].tolist(),
                         "c2": moves[:i + 1, 1].tolist(),
                         "c3": moves[:i + 1, 2].tolist()}
        done = i == len(states) - 1
        set_message(msg, f'Step {st["step"]}: centroids '
                         f'{"settled" if done else "still moving"}.')

    def reset():
        """Start again from random data points; every Lloyd state is computed here once."""
        try:
            prep = prepared(storage)
            init = initial_centroids(prep.X, STEP_K, seed=STEP_SEED)
            states = lloyd_steps(prep.X, init)
            storage["step_X"] = prep.X
            storage["steps"] = states
            storage["step_moves"] = _centroid_moves(init, states)
            storage["step_index"] = 0
            _show(0)
        except ValueError as exc:
            set_message(msg, str(exc), error=True)

    def step():
        """Advance one state; the first press also builds the states."""
        if "steps" not in storage:
            reset()
        if "steps" not in storage:
            return
        idx = min(storage.get("step_index", 0) + 1, len(storage["steps"]) - 1)
        storage["step_index"] = idx
        _show(idx)

    def refresh():
        if "steps" in storage:
            _show(storage.get("step_index", 0))
        else:
            set_message(msg, "Press Reset to start.")

    step_btn.on_click(step)
    reset_btn.on_click(reset)

    layout = row(
        column(step_btn, reset_btn, msg, width=320),
        column(scatter, path, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"step": step, "reset": reset, "refresh": refresh}
