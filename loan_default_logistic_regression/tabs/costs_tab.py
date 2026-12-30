"""Costs tab: how the best threshold depends on the cost of each error."""
import numpy as np
from bokeh.models import ColumnDataSource, Slider
from bokeh.plotting import figure
from bokeh.layouts import column

from module_theme import control_panel, tab_layout, draw_model, status_div, ok, COLORS

TAB = {"id": "costs", "title": "Costs", "order": 4}

RATIO_GRID = np.array([1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50], dtype=float)


def costs_tab_layout(engine, storage):
    """Build the costs tab; return (layout, actions)."""
    cost_ratio = Slider(title="Cost of a missed defaulter (multiple of a wrongly refused customer)",
                        start=1, end=50, value=5, step=1)
    threshold = Slider(title="Decision threshold (refuse if p at or above this)",
                       start=0.01, end=0.99, value=0.5, step=0.01)
    status = status_div()

    cost_src = ColumnDataSource(dict(t=[], cost=[]))
    cur_src = ColumnDataSource(dict(t=[], cost=[]))
    min_src = ColumnDataSource(dict(t=[], cost=[]))
    opt_src = ColumnDataSource(dict(r=[], t=[]))
    ratio_src = ColumnDataSource(dict(r=[], t=[]))

    cost_fig = figure(title="Total cost by threshold", height=340,
                      x_axis_label="decision threshold", y_axis_label="total cost (wrongly refused units)")
    draw_model(cost_fig, cost_src, "t", "cost", "Total cost")
    cost_fig.scatter("t", "cost", source=cur_src, size=12, color=COLORS["highlight2"],
                     legend_label="Current threshold")
    cost_fig.scatter("t", "cost", source=min_src, size=14, marker="diamond",
                     color=COLORS["highlight"], legend_label="Cost minimum")

    opt_fig = figure(title="Best threshold by cost ratio", height=300,
                     x_axis_label="cost ratio", y_axis_label="cost-minimising threshold",
                     x_axis_type="log")
    opt_fig.line("r", "t", source=opt_src, color=COLORS["truth"], legend_label="Best threshold")
    opt_fig.scatter("r", "t", source=ratio_src, size=12, color=COLORS["highlight"],
                    legend_label="Current ratio")

    def refresh():
        w = engine.current_weights(storage)
        r = float(cost_ratio.value)
        grid, costs, best = engine.cost_grid(w, r)
        cost_src.data = dict(t=grid, cost=costs)
        t = float(threshold.value)
        idx = int(round(t * 100)) - 1
        cur_src.data = dict(t=[t], cost=[costs[idx]])
        b_idx = int(np.argmin(np.abs(grid - best)))
        min_src.data = dict(t=[best], cost=[costs[b_idx]])
        bests = [engine.cost_grid(w, rr)[2] for rr in RATIO_GRID]
        opt_src.data = dict(r=RATIO_GRID, t=bests)
        ratio_src.data = dict(r=[r], t=[engine.cost_grid(w, r)[2]])
        status.text = ok(f"Cost-minimising threshold for ratio {r:g}: {best:.2f}.")

    cost_ratio.on_change("value", lambda attr, old, new: refresh())
    threshold.on_change("value", lambda attr, old, new: refresh())
    engine.subscribe(lambda weights: refresh())
    refresh()

    panel = control_panel(
        ("Costs", [cost_ratio]),
        ("Decision", [threshold, status]),
    )
    layout = tab_layout(panel, column(cost_fig, opt_fig, sizing_mode="stretch_width"),
                        intro="Set how costly a missed defaulter is compared with a wrongly refused good customer.")
    return layout, {"train": refresh, "refresh": refresh}
