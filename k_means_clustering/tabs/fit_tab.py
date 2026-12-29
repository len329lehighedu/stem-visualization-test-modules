"""Fit tab: pick two numeric columns and K, fit k-means, show clusters and elbow.

All settings live in storage (written by the widgets), so the same refresh
function serves the Fit button, every control and the tab opening.
"""
import numpy as np
from bokeh.models import ColumnDataSource, Select, Slider, Button
from bokeh.plotting import figure
from bokeh.layouts import column, row
from bokeh.transform import dodge

from engine.prepare import clean
from engine.state import cache_key, run_record
from tabs._shared import status, set_message, active_frame, pick_pair, CLUSTER_COLORS

TAB = {"title": "Fit", "order": 2}
BOOL_OPTIONS = [("false", "No"), ("true", "Yes")]
FIT_SEED = 0  # fixed seed: the main fit is reproducible; restarts use their own seed


def _point_colours(labels, frame, color_col, row_ids):
    """Cluster colours, or colours by a text column when one is chosen."""
    if color_col in (None, "none") or color_col not in frame.columns:
        return [CLUSTER_COLORS[int(l) % 10] for l in labels]
    text = frame[color_col].astype(str).to_numpy()[row_ids]
    palette = {v: CLUSTER_COLORS[i % 10] for i, v in enumerate(sorted(set(text)))}
    return [palette[t] for t in text]


def fit_tab_layout(engine, storage):
    """Build the Fit tab. Returns (layout, actions)."""
    storage.setdefault("k", 3)
    storage.setdefault("standardize", False)
    storage.setdefault("color_column", "none")
    numeric = storage.get("numeric_columns") or ["x", "y"]
    x_sel = Select(title="X column", value=storage.get("x_col") or numeric[0],
                   options=numeric, width=300)
    y_sel = Select(title="Y column", value=storage.get("y_col") or numeric[-1],
                   options=numeric, width=300)
    k = Slider(start=1, end=10, value=int(storage["k"]), step=1, title="K (clusters)", width=300)
    std = Select(title="Standardize", value="true" if storage["standardize"] else "false",
                 options=BOOL_OPTIONS, width=300)
    color = Select(title="Colour points by", value=storage["color_column"],
                   options=["none"], width=300)
    fit_btn = Button(label="Fit k-means", button_type="primary", width=300)
    msg = status("")

    before_src = ColumnDataSource(data={"column": ["x", "y"], "raw_x": [0.0, 0.0],
                                        "std_x": [0.0, 0.0]})
    before = figure(x_range=["x", "y"], height=300, sizing_mode="stretch_width",
                    title="Spread of each column: before and after standardization",
                    toolbar_location=None)
    before.vbar(x=dodge("column", -0.2, range=before.x_range), top="raw_x", width=0.35,
                source=before_src, color="#1f77b4", legend_label="before")
    before.vbar(x=dodge("column", 0.2, range=before.x_range), top="std_x", width=0.35,
                source=before_src, color="#ff7f0e", legend_label="after")
    before.yaxis.axis_label = "standard deviation"

    clus_src = ColumnDataSource(data={"x": [], "y": [], "c": [], "labels": []})
    cent_src = ColumnDataSource(data={"x": [], "y": []})
    clusters = figure(height=420, sizing_mode="stretch_width",
                      title="Clusters (crosses are centroids)", toolbar_location=None)
    clusters.scatter(x="x", y="y", color="c", size=7, alpha=0.7, source=clus_src)
    clusters.scatter(x="x", y="y", marker="cross", size=18, line_width=3,
                     color="black", source=cent_src)
    clusters.xaxis.axis_label = x_sel.value
    clusters.yaxis.axis_label = y_sel.value

    elbow_src = ColumnDataSource(data={"k": list(range(1, 11)), "wcss": [0.0] * 10})
    # The highlight uses its own field names so the elbow data stays the only "wcss" source.
    current_src = ColumnDataSource(data={"k_now": [], "wcss_now": []})
    elbow = figure(height=300, sizing_mode="stretch_width", title="Elbow: WCSS for K = 1 to 10",
                   toolbar_location=None)
    elbow.line(x="k", y="wcss", source=elbow_src, line_width=2)
    elbow.scatter(x="k", y="wcss", source=elbow_src, size=6)
    elbow.scatter(x="k_now", y="wcss_now", source=current_src, size=16, color="red", fill_alpha=0.3)
    elbow.xaxis.ticker = list(range(1, 11))
    elbow.xaxis.axis_label = "K (number of clusters)"
    elbow.yaxis.axis_label = "WCSS"

    def _sync_widgets(nums, x, y):
        """Offer the numeric columns and the text colour choices; align widget values."""
        x_sel.options = nums
        y_sel.options = nums
        if x_sel.value != x:
            x_sel.value = x
        if y_sel.value != y:
            y_sel.value = y
        color.options = ["none"] + list(storage.get("text_columns") or [])

    def _draw(result, prep, raw, frame, x, y, K, elbow_vals):
        """Write every source in one assignment each."""
        after = clean(frame, x, y, storage.get("missing_strategy", "drop"), True)
        before.x_range.factors = [x, y]
        before_src.data = {"column": [x, y],
                           "raw_x": raw.X.std(axis=0).tolist(),
                           "std_x": after.X.std(axis=0).tolist()}
        colours = _point_colours(result.labels, frame, storage.get("color_column"), prep.row_ids)
        clusters.xaxis.axis_label = x
        clusters.yaxis.axis_label = y
        clus_src.data = {"x": prep.X[:, 0].tolist(), "y": prep.X[:, 1].tolist(),
                         "c": colours, "labels": [int(l) for l in result.labels]}
        cent_src.data = {"x": result.centroids[:, 0].tolist(),
                         "y": result.centroids[:, 1].tolist()}
        elbow_src.data = {"k": list(range(1, 11)), "wcss": elbow_vals}
        current_src.data = {"k_now": [K], "wcss_now": [elbow_vals[K - 1]]}

    def refresh():
        """Fit on the current settings and redraw. Errors are shown, never raised."""
        try:
            frame = active_frame(storage)
            x, y, nums = pick_pair(storage, frame)
            _sync_widgets(nums, x, y)
            strategy = storage.get("missing_strategy", "drop")
            std = bool(storage.get("standardize", False))
            K = int(storage.get("k", 3))
            prep = clean(frame, x, y, strategy, std)
            raw = clean(frame, x, y, strategy, False)
            result = engine.fit(prep.X, K, seed=FIT_SEED)
            engine.set_standardization(prep.means, prep.sds)
            engine._standardized = std
            # The elbow depends on the data and settings, not on K, so it is cached.
            key = cache_key(str(id(frame)), x, y, strategy, std, len(prep.X))
            if storage.get("elbow_key") != key:
                storage["elbow"] = [float(v) for v in engine.elbow(prep.X, seed=FIT_SEED)]
                storage["elbow_key"] = key
            storage["run"] = run_record(result.labels, result.centroids, result.wcss,
                                        prep.sampled, prep.rows_affected,
                                        {"K": K, "standardize": std}, result.seed)
            storage["run_X"] = prep.X
            _draw(result, prep, raw, frame, x, y, K, storage["elbow"])
            note = " Rows were sampled to 5000 for speed." if prep.sampled else ""
            set_message(msg, f"K={K}, WCSS={result.wcss:.3f}.{note}")
            storage["status"] = "ok"
        except ValueError as exc:
            storage["status"] = str(exc)
            set_message(msg, str(exc), error=True)
            clus_src.data = {"x": [], "y": [], "c": [], "labels": []}
            cent_src.data = {"x": [], "y": []}

    def on_x(attr, old, new):
        storage["x_col"] = new
        refresh()

    def on_y(attr, old, new):
        storage["y_col"] = new
        refresh()

    def on_k(attr, old, new):
        storage["k"] = int(new)
        refresh()

    def on_std(attr, old, new):
        storage["standardize"] = new == "true"
        refresh()

    def on_color(attr, old, new):
        storage["color_column"] = new
        refresh()

    x_sel.on_change("value", on_x)
    y_sel.on_change("value", on_y)
    k.on_change("value", on_k)
    std.on_change("value", on_std)
    color.on_change("value", on_color)
    fit_btn.on_click(refresh)

    layout = row(
        column(x_sel, y_sel, k, std, color, fit_btn, msg, width=320),
        column(clusters, row(before, elbow, sizing_mode="stretch_width"),
               sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"fit": refresh, "refresh": refresh}
