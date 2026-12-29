"""Restarts tab: compare the main fit with a single-start run on a new seed."""
from bokeh.models import ColumnDataSource, Slider, Button, LabelSet
from bokeh.plotting import figure
from bokeh.layouts import column, row

from tabs._shared import status, set_message, CLUSTER_COLORS

TAB = {"title": "Restarts", "order": 4}


def _scatter(title):
    src = ColumnDataSource(data={"x": [], "y": [], "c": []})
    cent = ColumnDataSource(data={"x": [], "y": []})
    fig = figure(height=320, sizing_mode="stretch_width", title=title, toolbar_location=None)
    fig.scatter(x="x", y="y", color="c", size=6, alpha=0.7, source=src)
    fig.scatter(x="x", y="y", marker="cross", size=16, line_width=3, color="black", source=cent)
    return fig, src, cent


def restarts_tab_layout(engine, storage):
    """Build the Restarts tab. Returns (layout, actions)."""
    storage.setdefault("seed", 0)
    seed = Slider(start=0, end=99, value=int(storage["seed"]), step=1,
                  title="Random seed", width=300)
    rerun_btn = Button(label="Re-run with new seed", button_type="primary", width=300)
    msg = status("")
    fig_a, src_a, cent_a = _scatter("Previous run (10 starts)")
    fig_b, src_b, cent_b = _scatter("New start (1 start)")
    bar_src = ColumnDataSource(data={"run": ["previous", "new start"], "wcss": [0.0, 0.0],
                                     "label": ["", ""]})
    bar = figure(x_range=["previous", "new start"], height=280, sizing_mode="stretch_width",
                 title="WCSS comparison", toolbar_location=None)
    bar.vbar(x="run", top="wcss", width=0.5, source=bar_src, color="#1f77b4")
    bar_labels = LabelSet(x="run", y="wcss", text="label", text_align="center",
                          y_offset=4, source=bar_src)
    bar.add_layout(bar_labels)
    bar.yaxis.axis_label = "WCSS (within-cluster sum of squares)"
    bar.xaxis.axis_label = "run"

    def _axis_names(fig):
        x = storage.get("x_col") or "x"
        y = storage.get("y_col") or "y"
        fig.xaxis.axis_label = x
        fig.yaxis.axis_label = y

    def _draw_a():
        run = storage.get("run")
        if run is None:
            return
        X = storage["run_X"]
        _axis_names(fig_a)
        src_a.data = {"x": X[:, 0].tolist(), "y": X[:, 1].tolist(),
                      "c": [CLUSTER_COLORS[int(l) % 10] for l in run["labels"]]}
        cent_a.data = {"x": run["centroids"][:, 0].tolist(),
                       "y": run["centroids"][:, 1].tolist()}

    def rerun():
        """One k-means++ start on the same points as the main fit, with the chosen seed."""
        try:
            run = storage.get("run")
            if run is None:
                raise ValueError("Fit the model on the Fit tab first.")
            X = storage["run_X"]
            K = int(run["config"]["K"])
            new = engine.single_start(X, K, seed=int(storage.get("seed", 0)))
            _draw_a()
            _axis_names(fig_b)
            src_b.data = {"x": X[:, 0].tolist(), "y": X[:, 1].tolist(),
                          "c": [CLUSTER_COLORS[int(l) % 10] for l in new.labels]}
            cent_b.data = {"x": new.centroids[:, 0].tolist(),
                           "y": new.centroids[:, 1].tolist()}
            prev_w = float(run["wcss"])
            new_w = float(new.wcss)
            bar_src.data = {"run": ["previous", "new start"],
                            "wcss": [prev_w, new_w],
                            "label": [f"{prev_w:.3f}", f"{new_w:.3f}"]}
            set_message(msg, f'Seed {storage["seed"]}: WCSS {new_w:.3f} '
                             f'vs previous {prev_w:.3f}.')
        except ValueError as exc:
            set_message(msg, str(exc), error=True)

    def on_seed(attr, old, new):
        storage["seed"] = int(new)

    def refresh():
        _draw_a()

    seed.on_change("value", on_seed)
    rerun_btn.on_click(rerun)

    layout = row(
        column(seed, rerun_btn, msg, width=320),
        column(row(fig_a, fig_b, sizing_mode="stretch_width"), bar, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"rerun": rerun, "refresh": refresh}
