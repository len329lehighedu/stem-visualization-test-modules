"""Growth tab: size experiment comparing both sorts at sizes 10, 50 and 200."""

from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, FactorRange, Slider, Span
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, COLORS, section_label, status_div, ok, error
from engine.storage_keys import EXPERIMENT_RESULT, EXPERIMENT_SETTINGS

TAB = {"title": "Growth"}

BASE = "#9aa5b1"
PIVOT = "#2d9cdb"


def growth_tab_layout(engine, storage):
    """Build the growth tab; returns (layout, actions)."""
    trials = Slider(start=1, end=30, value=10, step=1, title="Trials per size", width=CONTROL_WIDTH)
    run_button = Button(label="Run size experiment", button_type="primary", width=CONTROL_WIDTH)
    status = status_div()
    note = Div(text="Reference: n^2/2 (bubble worst case) versus n log2 n (typical quicksort growth).",
               width=CONTROL_WIDTH)

    curve_src = ColumnDataSource(data={"n": [], "bubble": [], "quick": [], "n2": [], "nlogn": []})
    ratio_src = ColumnDataSource(data={"n": [], "ratio": []})

    growth = figure(title="Mean comparisons against list length n", height=MAIN_HEIGHT,
                    sizing_mode="stretch_width", tools="",
                    x_axis_label="list length n", y_axis_label="comparisons")
    growth.line(x="n", y="bubble", color=BASE, line_width=2, legend_label="bubble sort", source=curve_src)
    growth.line(x="n", y="quick", color=PIVOT, line_width=2, legend_label="quicksort", source=curve_src)
    growth.line(x="n", y="n2", color=BASE, line_dash="dashed", legend_label="n²/2", source=curve_src)
    growth.line(x="n", y="nlogn", color=PIVOT, line_dash="dashed", legend_label="n log₂ n",
                source=curve_src)
    growth.legend.location = "top_left"

    ratio = figure(title="Bubble / quicksort ratio by size", height=DIAGNOSTIC_HEIGHT,
                   sizing_mode="stretch_width", tools="", x_range=FactorRange(factors=[]),
                   x_axis_label="list length n", y_axis_label="ratio (bubble / quicksort)")
    ratio.vbar(x="n", top="ratio", width=0.5, color=PIVOT, source=ratio_src)
    ratio.add_layout(Span(location=1, dimension="width", line_color=COLORS["muted"], line_dash="dashed",
                          line_width=1.5))

    def _draw(result):
        curve_src.data = {"n": result["sizes"], "bubble": result["bubble_mean"],
                          "quick": result["quick_mean"], "n2": result["n2_half"],
                          "nlogn": result["nlogn"]}
        ratio_src.data = {"n": [str(n) for n in result["sizes"]], "ratio": result["ratio"]}
        ratio.x_range.factors = [str(n) for n in result["sizes"]]

    def run_experiment():
        settings = {"trials": int(trials.value), "seed": 42}
        cached = storage.get(EXPERIMENT_SETTINGS)
        if cached == settings and EXPERIMENT_RESULT in storage:
            _draw(storage[EXPERIMENT_RESULT])
            status.text = ok("Showing the stored result for these settings.")
            return
        try:
            result = engine.run_size_experiment(trials=settings["trials"], seed=settings["seed"])
        except ValueError as exc:
            status.text = error(str(exc))
            return
        storage[EXPERIMENT_SETTINGS] = settings
        storage[EXPERIMENT_RESULT] = result
        _draw(result)
        status.text = ok("Experiment finished.")

    def refresh():
        if EXPERIMENT_RESULT in storage:
            _draw(storage[EXPERIMENT_RESULT])

    run_button.on_click(run_experiment)

    controls = column(section_label("Size experiment"), trials, run_button, status, note,
                      width=CONTROL_WIDTH + 20)
    layout = row(controls,
                 column(growth, ratio, sizing_mode="stretch_width"),
                 sizing_mode="stretch_width")
    actions = {"run_experiment": run_experiment, "refresh": refresh}
    return layout, actions
