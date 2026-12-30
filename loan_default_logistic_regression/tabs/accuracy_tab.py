"""Accuracy tab: why 90% accuracy can hide a useless model."""
import math

from bokeh.models import ColumnDataSource, Slider, Toggle, LinearColorMapper, FixedTicker, DataTable, TableColumn
from bokeh.plotting import figure
from bokeh.layouts import column

from module_theme import control_panel, tab_layout, status_div, ok, COLORS

TAB = {"id": "accuracy", "title": "Accuracy trap", "order": 3}

METRICS = ["accuracy", "precision", "recall"]
MODEL_BAR = "#0e7490"
BASELINE_BAR = "#3b3b3b"


def _fmt(value):
    """Readable metric: undefined when the denominator was zero."""
    return "undefined" if value is None else f"{value:.3f}"


def _bar(value):
    """Bar height for a metric; an undefined metric draws no bar (NaN), so the gap shows."""
    return math.nan if value is None else float(value)


def accuracy_tab_layout(engine, storage):
    """Build the accuracy tab; return (layout, actions)."""
    threshold = Slider(title="Decision threshold (refuse if p at or above this)",
                       start=0.01, end=0.99, value=0.5, step=0.01)
    show_baseline = Toggle(label="Show approve-everyone baseline", button_type="primary", active=True)
    status = status_div()

    matrix_src = ColumnDataSource(dict(pred=["approve", "approve", "refuse", "refuse"],
                                       truth=["repaid", "defaulted", "repaid", "defaulted"],
                                       count=[0, 0, 0, 0]))
    # One group per metric: the model bar and the baseline bar side by side.
    # Precision of the baseline is undefined (no one refused): its bar is NaN and a label marks the gap.
    bars_src = ColumnDataSource(dict(x=[0.0, 1.0, 2.0], metric=METRICS,
                                     baseline=[0.0, 0.0, 0.0], model=[0.0, 0.0, 0.0],
                                     x_base=[-0.2, 0.8, 1.8], x_model=[0.2, 1.2, 2.2],
                                     gap_x=[0.0, 1.0, 2.0], gap_y=[0.0, 0.0, 0.0], gap_text=["", "", ""]))

    mapper = LinearColorMapper(palette="Blues256", low=0, high=1)
    heat = figure(title="Confusion matrix", height=340, x_range=["approve", "refuse"],
                  y_range=["defaulted", "repaid"], x_axis_label="predicted decision",
                  y_axis_label="true outcome", tools="")
    heat.rect(x="pred", y="truth", width=1, height=1, source=matrix_src,
              fill_color={"field": "count", "transform": mapper}, line_color="white")
    heat.text(x="pred", y="truth", text="count", source=matrix_src, text_align="center",
              text_baseline="middle", text_font_size="14pt")

    bars = figure(title="Accuracy, precision and recall", height=340,
                  y_range=(0, 1), y_axis_label="value", tools="")
    bars.xaxis.ticker = FixedTicker(ticks=[0, 1, 2])
    bars.xaxis.major_label_overrides = {0: "accuracy", 1: "precision", 2: "recall"}
    bars.vbar(x="x_base", top="baseline", width=0.35, source=bars_src, color=BASELINE_BAR,
              legend_label="Approve-everyone baseline")
    bars.vbar(x="x_model", top="model", width=0.35, source=bars_src, color=MODEL_BAR,
              legend_label="Your model")
    bars.text(x="gap_x", y="gap_y", text="gap_text", source=bars_src, text_align="center",
              text_baseline="bottom", text_font_size="11px", text_color="#4b5563")

    # Three columns: the measure, the model and the baseline side by side.
    readout_src = ColumnDataSource(dict(measure=METRICS, model=["undefined"] * 3, baseline=["undefined"] * 3))
    readout = DataTable(source=readout_src, index_position=None, height=130, sizing_mode="stretch_width",
                        columns=[TableColumn(field="measure", title="Measure"),
                                 TableColumn(field="model", title="Your model"),
                                 TableColumn(field="baseline", title="Approve-everyone")])

    def refresh():
        w = engine.current_weights(storage)
        t = float(threshold.value)
        c = engine.confusion(w, t)
        base = engine.baseline()
        matrix_src.data = dict(
            pred=["approve", "approve", "refuse", "refuse"],
            truth=["repaid", "defaulted", "repaid", "defaulted"],
            count=[c["TN"], c["FN"], c["FP"], c["TP"]],
        )
        model_vals = [_bar(c["accuracy"]), _bar(c["precision"]), _bar(c["recall"])]
        base_vals = [_bar(base["accuracy"]), _bar(base["precision"]), _bar(base["recall"])]
        # Every column has one entry per metric group, so the source stays rectangular.
        gap_y = [0.0, 0.0, 0.0]
        gap_text = ["", "", ""]
        if not show_baseline.active:
            base_vals = [math.nan, math.nan, math.nan]
        elif base["precision"] is None:
            gap_y = [0.0, 0.02, 0.0]
            gap_text = ["", "baseline precision undefined", ""]
        bars_src.data = dict(x=[0.0, 1.0, 2.0], metric=METRICS,
                             baseline=base_vals, model=model_vals,
                             x_base=[-0.2, 0.8, 1.8], x_model=[0.2, 1.2, 2.2],
                             gap_x=[0.0, 1.0, 2.0], gap_y=gap_y, gap_text=gap_text)
        readout_src.data = dict(
            measure=METRICS,
            model=[_fmt(c["accuracy"]), _fmt(c["precision"]), _fmt(c["recall"])],
            baseline=[_fmt(base["accuracy"]), _fmt(base["precision"]), _fmt(base["recall"])],
        )
        status.text = ok(f"Threshold {t:.2f}: model accuracy {c['accuracy']:.3f}.")

    threshold.on_change("value", lambda attr, old, new: refresh())
    show_baseline.on_change("active", lambda attr, old, new: refresh())
    engine.subscribe(lambda weights: refresh())
    refresh()

    panel = control_panel(
        ("Decision", [threshold]),
        ("Comparison", [show_baseline, status]),
    )
    layout = tab_layout(panel, column(heat, bars, sizing_mode="stretch_width"), readout,
                        intro="Compare the approve-everyone baseline with your model at the same threshold.")
    return layout, {"train": refresh, "refresh": refresh}
