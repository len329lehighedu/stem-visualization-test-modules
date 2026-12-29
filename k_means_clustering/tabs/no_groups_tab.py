"""No-groups tab: fit k-means on uniform random points with no real groups."""
from bokeh.models import ColumnDataSource, Slider, Button, Div
from bokeh.plotting import figure
from bokeh.layouts import column, row

from engine.examples import make_example
from engine.prepare import clean
from tabs._shared import status, CLUSTER_COLORS

TAB = {"title": "No groups", "order": 5}


def no_groups_tab_layout(engine, storage):
    """Build the No-groups tab. Returns (layout, actions)."""
    k = Slider(start=1, end=10, value=3, step=1, title="K (clusters)", width=300)
    btn = Button(label="Fit on uniform data", button_type="primary", width=300)
    msg = status("")
    clus_src = ColumnDataSource(data={"x": [], "y": [], "c": []})
    cent_src = ColumnDataSource(data={"x": [], "y": []})
    clusters = figure(height=420, sizing_mode="stretch_width", title="Uniform points, K clusters",
                      toolbar_location=None)
    clusters.scatter(x="x", y="y", color="c", size=7, alpha=0.7, source=clus_src)
    clusters.scatter(x="x", y="y", marker="cross", size=18, line_width=3,
                     color="black", source=cent_src)
    clusters.xaxis.axis_label = "x"
    clusters.yaxis.axis_label = "y"
    elbow_src = ColumnDataSource(data={"k": list(range(1, 11)), "wcss": [0.0] * 10})
    elbow = figure(height=300, width=440, title="Elbow on uniform data", toolbar_location=None)
    elbow.line(x="k", y="wcss", source=elbow_src, line_width=2)
    elbow.scatter(x="k", y="wcss", source=elbow_src, size=6)
    elbow.xaxis.ticker = list(range(1, 11))
    elbow.xaxis.axis_label = "K (number of clusters)"
    elbow.yaxis.axis_label = "WCSS"

    def fit():
        try:
            frame = make_example("uniform", seed=3)
            prep = clean(frame, "x", "y", "drop", False)
            K = int(k.value)
            result = engine.fit(prep.X, K, seed=0)
            clus_src.data = {"x": prep.X[:, 0].tolist(), "y": prep.X[:, 1].tolist(),
                             "c": [CLUSTER_COLORS[int(l) % 10] for l in result.labels],
                             "labels": [int(l) for l in result.labels]}
            cent_src.data = {"x": result.centroids[:, 0].tolist(),
                             "y": result.centroids[:, 1].tolist()}
            vals = engine.elbow(prep.X, seed=0)
            elbow_src.data = {"k": list(range(1, 11)), "wcss": [float(v) for v in vals]}
            msg.text = (f'<p style="color:#333333">K={K} clusters returned on uniform data. '
                        f'WCSS(2)/WCSS(1) = {vals[1] / vals[0]:.3f}.</p>')
        except ValueError as exc:
            msg.text = f'<p style="color:#b00020">{exc}</p>'

    def refresh():
        msg.text = '<p style="color:#333333">Press the button to fit on uniform data.</p>'

    btn.on_click(fit)

    layout = row(
        column(k, btn, msg, width=320),
        column(clusters, elbow, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"fit": fit, "refresh": refresh}
