"""Noise and mistakes tab: scatter, R-squared spread and the mistakes panel."""
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Div, Slider, Button, FactorRange, LabelSet
from bokeh.plotting import figure
from bokeh.transform import factor_cmap

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, PALETTE, section_label, status_div, ok, error
from engine.kinetics import rate_curve, add_noise, span_end, identify_order
from engine.validate import validate_inputs
from engine.content import MISTAKES, STATUS_NOISE_WARNING

TAB = {"id": "noise", "title": "Noise and mistakes", "order": 50}

ORDER_NAMES = ["zero", "first", "second"]
DEFAULT_A0 = 1.0
TRUE_ORDER = 1
DEFAULT_NOISE = 0.02  # mol/L: visible scatter around the true curve
R2_AXIS_MIN = 0.85  # bars differ by small amounts, so zoom the axis to show them


def noise_tab_layout(engine, storage):
    """Build the noise tab. Returns (layout, actions)."""
    noise_slider = Slider(start=0.0, end=0.10, value=DEFAULT_NOISE, step=0.005,
                          title="Noise sd (mol/L)", width=CONTROL_WIDTH)
    k_slider = Slider(start=0.005, end=0.5, value=0.05, step=0.005,
                      title="Rate constant k", width=CONTROL_WIDTH)
    noise_run = Button(label="Refit with noise", button_type="primary", width=CONTROL_WIDTH)
    status = status_div()
    mistakes = Div(text="<ul>" + "".join(f"<li>{m}</li>" for m in MISTAKES) + "</ul>",
                   width=CONTROL_WIDTH)

    data_src = ColumnDataSource(data=dict(t=[], a=[]))
    true_src = ColumnDataSource(data=dict(t=[], a=[]))
    bar_src = ColumnDataSource(data=dict(order=ORDER_NAMES, r2=[0.0, 0.0, 0.0],
                                         label=["0.000", "0.000", "0.000"]))

    main = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                  title="Noisy data and the true first-order curve",
                  x_axis_label="time (s)", y_axis_label="[A] (mol/L)")
    main.scatter(x="t", y="a", source=data_src, size=6, color="#1f77b4", legend_label="noisy data")
    main.line(x="t", y="a", source=true_src, line_width=2, color="#d62728", legend_label="true curve")
    main.legend.location = "top_right"

    bars = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                  title="R-squared for each order", x_range=FactorRange(*ORDER_NAMES),
                  y_axis_label="R-squared")
    bars.vbar(x="order", top="r2", width=0.6, source=bar_src,
              color=factor_cmap("order", PALETTE, ORDER_NAMES))
    # Labels sit just above each bar; the axis top leaves room so none is clipped.
    labels = LabelSet(x="order", y="r2", text="label", source=bar_src,
                      text_align="center", y_offset=6, text_font_size="12px")
    bars.add_layout(labels)
    bars.y_range.start = R2_AXIS_MIN
    bars.y_range.end = 1.03

    def refresh():
        """Recompute the noisy data and R-squared bars for the current controls."""
        noise = float(noise_slider.value)
        k = float(k_slider.value)
        try:
            validate_inputs(k=k, noise=noise)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        t, a = rate_curve(TRUE_ORDER, DEFAULT_A0, k, span_end(TRUE_ORDER, DEFAULT_A0, k))
        a_noisy, dropped = add_noise(a, noise, seed=42)
        true_src.data = dict(t=t, a=a)
        data_src.data = dict(t=t, a=a_noisy)
        ident = engine.identify_order(t, a_noisy)
        r2 = [ident["r2"][0], ident["r2"][1], ident["r2"][2]]
        bar_src.data = dict(order=ORDER_NAMES, r2=r2,
                            label=[f"{v:.3f}" for v in r2])
        msg = STATUS_NOISE_WARNING if ident["warning"] else "Noise updated."
        if dropped:
            msg += f" {dropped} point(s) clipped to the floor."
        status.text = error(msg) if ident["warning"] else ok(msg)

    def run():
        """Refit with the current noise level (same as refresh, explicit button)."""
        refresh()

    noise_slider.on_change("value", lambda attr, old, new: refresh())
    k_slider.on_change("value", lambda attr, old, new: refresh())
    noise_run.on_click(run)

    layout = row(
        column(noise_slider, k_slider, noise_run, status, section_label("Common mistakes"),
               mistakes, width=CONTROL_WIDTH + 20),
        column(main, section_label("Order comparison"), bars, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    refresh()
    return layout, {"run": run, "refresh": refresh}
