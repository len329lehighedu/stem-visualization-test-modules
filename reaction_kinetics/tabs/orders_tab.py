"""Orders tab: three integrated rate laws side by side."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Slider, Toggle
from bokeh.plotting import figure
from bokeh.transform import factor_cmap

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, PALETTE, section_label, status_div, ok, error
from engine.kinetics import span_end
from engine.validate import validate_inputs, check_span

TAB = {"id": "orders", "title": "Orders", "order": 10}

ORDER_LABELS = ["zero order", "first order", "second order"]
# Wider, log-spaced range so the half-life dependence on [A]0 is visible for all three orders.
A0_RANGE = np.logspace(np.log10(0.2), np.log10(5.0), 41)


def _by_order(source):
    """One source per order, kept in step with the shared one: Bokeh draws a line only from a source of its own."""
    parts = {label: ColumnDataSource(data={name: [] for name in source.data}) for label in ORDER_LABELS}

    def split(attr, old, new):
        for label, part in parts.items():
            rows = [i for i, name in enumerate(new["label"]) if name == label]
            part.data = {name: [values[i] for i in rows] for name, values in new.items()}

    source.on_change("data", split)
    return parts


def orders_tab_layout(engine, storage):
    """Build the orders tab. Returns (layout, actions)."""
    a0_slider = Slider(start=0.1, end=2.0, value=1.0, step=0.1,
                       title="Initial concentration [A]0 (mol/L)", width=CONTROL_WIDTH)
    k_slider = Slider(start=0.005, end=0.5, value=0.05, step=0.005,
                      title="Rate constant k", width=CONTROL_WIDTH)
    halflife_toggle = Toggle(label="Show half-life markers", active=True, width=CONTROL_WIDTH)
    status = status_div()

    curve_src = ColumnDataSource(data=dict(t=[], a=[], label=[]))
    hl_src = ColumnDataSource(data=dict(hl=[], a=[], label=[]))
    hl_curve_src = ColumnDataSource(data=dict(a0=[], hl=[], label=[]))

    main = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                  title="[A] against time for each order",
                  x_axis_label="time (s)", y_axis_label="[A] (mol/L)")
    # A line takes one plain colour, so each order gets its own line over a group view of the shared source.
    curves = _by_order(curve_src)
    for label, colour in zip(ORDER_LABELS, PALETTE):
        main.line(x="t", y="a", source=curves[label], line_width=2, color=colour, legend_label=label)
    main.scatter(x="t", y="a", source=curve_src, size=5,
                 color=factor_cmap("label", PALETTE, ORDER_LABELS))
    main.legend.location = "top_right"

    hl_markers = main.scatter(x="hl", y="a", source=hl_src, size=10, marker="diamond",
                              color=factor_cmap("label", PALETTE, ORDER_LABELS))

    diag = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                  title="Half-life against [A]0",
                  x_axis_label="[A]0 (mol/L)", y_axis_label="half-life (s)",
                  x_axis_type="log", y_axis_type="log")
    half_lives = _by_order(hl_curve_src)
    for label, colour in zip(ORDER_LABELS, PALETTE):
        diag.line(x="a0", y="hl", source=half_lives[label], line_width=2, color=colour, legend_label=label)
    diag.legend.location = "top_right"

    def refresh():
        a0 = float(a0_slider.value)
        k = float(k_slider.value)
        try:
            validate_inputs(a0=a0, k=k)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        t_max = max(span_end(o, a0, k) for o in (0, 1, 2))
        t_all, a_all, labels = [], [], []
        hl_t, hl_a, hl_label = [], [], []
        for order, label in zip((0, 1, 2), ORDER_LABELS):
            t, a = engine.rate_curve(order, a0, k, span_end(order, a0, k))
            t_all += list(t)
            a_all += list(a)
            labels += [label] * len(t)
            hl = engine.half_life(order, a0, k)
            # Marker at the half-life time: [A] reaches half its start there (interpolated on the curve).
            a_at_hl = float(np.interp(hl, t, a)) if hl <= t[-1] else float(a[-1])
            hl_t.append(hl)
            hl_a.append(a_at_hl)
            hl_label.append(label)
        curve_src.data = dict(t=t_all, a=a_all, label=labels)
        main.x_range.start = 0.0
        main.x_range.end = float(t_max)
        hl_src.data = dict(hl=hl_t, a=hl_a, label=hl_label)
        # Half-life against [A]0 over the wider range, one line per order, checked against the closed forms.
        curve_a0 = []
        curve_hl = []
        curve_label = []
        for order, label in zip((0, 1, 2), ORDER_LABELS):
            for a0_val in A0_RANGE:
                curve_a0.append(float(a0_val))
                curve_hl.append(engine.half_life(order, float(a0_val), k))
                curve_label.append(label)
        hl_curve_src.data = dict(a0=curve_a0, hl=curve_hl, label=curve_label)
        hl_markers.visible = bool(halflife_toggle.active)
        warning = check_span(float(span_end(2, a0, k)), engine.half_life(2, a0, k))
        status.text = ok("Curves updated.") if not warning else error(warning)

    a0_slider.on_change("value", lambda attr, old, new: refresh())
    k_slider.on_change("value", lambda attr, old, new: refresh())
    halflife_toggle.on_change("active", lambda attr, old, new: refresh())

    layout = row(
        column(a0_slider, k_slider, halflife_toggle, status, width=CONTROL_WIDTH + 20),
        column(main, section_label("Half-life check"), diag, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    refresh()
    return layout, {"refresh": refresh}
