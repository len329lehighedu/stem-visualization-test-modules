"""Herd threshold tab: vaccination sweep against the threshold 1 - 1/R0."""
import numpy as np
from bokeh.models import ColumnDataSource, Slider, Button, Span
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, status_div, ok, error

TAB = {"title": "Herd threshold", "order": 3}

SEEDS_PER_COVERAGE = 20  # AC2: 20 seeds per coverage so the take-off shares are not too noisy


def herd_tab_layout(engine, storage):
    r0 = Slider(title="Basic reproduction number R0 (no unit)", start=0.5, end=6, value=2.5, step=0.1)
    run_btn = Button(label="Run coverage sweep", button_type="primary")
    status = status_div()
    storage.setdefault("herd", {})

    dots_src = ColumnDataSource(dict(x=[], y=[]))
    p = figure(title="Take-off share against vaccination coverage", x_axis_label="vaccination coverage (%)",
               y_axis_label="share of runs that took off (%)", sizing_mode="stretch_width", height=460, y_range=(-5, 105))
    p.scatter("x", "y", source=dots_src, size=10, color="#d93025", legend_label="take-off rate")
    thresh = Span(location=0, dimension="width", line_color="#202124", line_dash="dashed", line_width=2)
    p.add_layout(thresh)
    # Legend entry for the dashed threshold line, drawn as a dashed glyph.
    p.line([0, 1], [0, 0], line_color="#202124", line_dash="dashed", line_width=2, legend_label="threshold 1 - 1/R0", visible=False)
    p.legend.location = "top_right"

    def show(res):
        cov = np.asarray(res["coverage"], dtype=float)
        dots_src.data = dict(x=cov, y=100.0 * np.asarray(res["takeoff_share"]))
        thresh.location = float(res["threshold_pct"])

    def run():
        try:
            r = float(r0.value)
            if not (0.5 <= r <= 6):
                raise ValueError("R0 must be between 0.5 and 6.")
            res = engine.coverage_sweep(r, runs=SEEDS_PER_COVERAGE)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        storage["herd"]["sweep"] = res
        show(res)
        status.text = ok(f"Sweep done with {SEEDS_PER_COVERAGE} seeds per coverage. Threshold 1 - 1/R0 = {res['threshold_pct']:.0f}%.")

    def refresh():
        res = storage["herd"].get("sweep")
        if res is None:
            # Draw the default sweep when the tab opens instead of empty plots.
            try:
                res = engine.coverage_sweep(float(r0.value), runs=SEEDS_PER_COVERAGE)
            except ValueError as exc:
                status.text = error(str(exc))
                return
            storage["herd"]["sweep"] = res
            show(res)
            status.text = ok("Default sweep shown. The dashed line is 1 - 1/R0.")
            return
        show(res)

    run_btn.on_click(run)
    refresh()
    panel = control_panel(("1 Disease", [r0]), ("2 Run", [run_btn, status]))
    return tab_layout(panel, [p], intro=f"Each dot is the share of {SEEDS_PER_COVERAGE} runs that took off at a coverage. The dashed line is the threshold 1 - 1/R0."), {"run": run, "refresh": refresh}
