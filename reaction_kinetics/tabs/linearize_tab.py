"""Linearize tab: which of the three linear plots is straight."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Div, Select, Slider, Button
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error
from engine.kinetics import rate_curve, add_noise, span_end, identify_order
from engine.validate import validate_inputs

TAB = {"id": "linearize", "title": "Linearize", "order": 20}

ORDER_OPTIONS = {"zero": "0", "first": "1", "second": "2"}
DEFAULT_A0 = 1.0


def linearize_tab_layout(engine, storage):
    """Build the linearize tab. Returns (layout, actions)."""
    order_pick = Select(title="Order to test", value="first",
                        options=list(ORDER_OPTIONS.keys()), width=CONTROL_WIDTH)
    k_slider = Slider(start=0.005, end=0.5, value=0.05, step=0.005,
                      title="Rate constant k", width=CONTROL_WIDTH)
    noise_slider = Slider(start=0.0, end=0.10, value=0.0, step=0.005,
                          title="Noise sd (mol/L)", width=CONTROL_WIDTH)
    fit_btn = Button(label="Fit straight line", button_type="primary", width=CONTROL_WIDTH)
    status = status_div()
    r2_text = Div(text="", width=CONTROL_WIDTH)

    data_conc = ColumnDataSource(data=dict(t=[], y=[]))
    fit_conc = ColumnDataSource(data=dict(t=[], y=[]))
    data_ln = ColumnDataSource(data=dict(t=[], y=[]))
    fit_ln = ColumnDataSource(data=dict(t=[], y=[]))
    data_inv = ColumnDataSource(data=dict(t=[], y=[]))
    fit_inv = ColumnDataSource(data=dict(t=[], y=[]))

    def make_plot(title, ylabel, main_fig=False, legend_loc="top_right"):
        p = figure(height=MAIN_HEIGHT if main_fig else DIAGNOSTIC_HEIGHT,
                   sizing_mode="stretch_width", title=title,
                   x_axis_label="time (s)", y_axis_label=ylabel)
        p.legend.location = legend_loc
        return p

    p_conc = make_plot("[A] against t", "[A] (mol/L)", main_fig=True)
    # Legend bottom-left on the 1/[A] plot so it clears the highest points at the top.
    p_ln = make_plot("ln[A] against t", "ln[A]")
    p_inv = make_plot("1/[A] against t", "1/[A] (1/(mol/L))", legend_loc="bottom_left")
    for p, d, f in ((p_conc, data_conc, fit_conc), (p_ln, data_ln, fit_ln),
                    (p_inv, data_inv, fit_inv)):
        p.scatter(x="t", y="y", source=d, size=6, color="#1f77b4", legend_label="data")
        p.line(x="t", y="y", source=f, line_width=2, color="#d62728", legend_label="fit")

    def refresh():
        """Compute the data and the fit for the chosen order; no fit line until the button."""
        k = float(k_slider.value)
        noise = float(noise_slider.value)
        try:
            validate_inputs(k=k, noise=noise)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        order = int(ORDER_OPTIONS[order_pick.value])
        t_end = span_end(order, DEFAULT_A0, k)
        t, a = rate_curve(order, DEFAULT_A0, k, t_end)
        a_noisy, dropped = add_noise(a, noise, seed=42)
        lin = engine.linearized(t, a_noisy, order)
        data_conc.data = dict(t=t, y=lin["conc"]["y"])
        data_ln.data = dict(t=t, y=lin["ln"]["y"])
        data_inv.data = dict(t=t, y=lin["inv"]["y"])
        # Extend the 1/[A] y-range so the largest value is not clipped at the top edge.
        inv_max = float(np.max(lin["inv"]["y"]))
        p_inv.y_range.start = 0.0
        p_inv.y_range.end = inv_max * 1.1 if inv_max > 0 else 1.0
        for f in (fit_conc, fit_ln, fit_inv):
            f.data = dict(t=[], y=[])
        msg = f"Dropped {dropped} noisy point(s) clipped to the floor." if dropped else "Data updated."
        status.text = ok(msg)
        r2_text.text = ""

    def fit():
        """Draw the least-squares lines and report R-squared for the three plots."""
        k = float(k_slider.value)
        noise = float(noise_slider.value)
        try:
            validate_inputs(k=k, noise=noise)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        order = int(ORDER_OPTIONS[order_pick.value])
        t_end = span_end(order, DEFAULT_A0, k)
        t, a = rate_curve(order, DEFAULT_A0, k, t_end)
        a_noisy, _ = add_noise(a, noise, seed=42)
        lin = engine.linearized(t, a_noisy, order)
        fit_conc.data = dict(t=t, y=lin["conc"]["fit_y"])
        fit_ln.data = dict(t=t, y=lin["ln"]["fit_y"])
        fit_inv.data = dict(t=t, y=lin["inv"]["fit_y"])
        r2 = {key: lin[key]["fit"]["r2"] for key in ("conc", "ln", "inv")}
        r2_text.text = (f"<b>R-squared</b>: [A] vs t {r2['conc']:.4f}, "
                        f"ln[A] vs t {r2['ln']:.4f}, 1/[A] vs t {r2['inv']:.4f}")
        status.text = ok("Straight-line fit drawn.")

    order_pick.on_change("value", lambda attr, old, new: refresh())
    k_slider.on_change("value", lambda attr, old, new: refresh())
    noise_slider.on_change("value", lambda attr, old, new: refresh())
    fit_btn.on_click(fit)

    layout = row(
        column(order_pick, k_slider, noise_slider, fit_btn, r2_text, status,
               width=CONTROL_WIDTH + 20),
        column(p_conc, section_label("Linearized plots"),
               row(p_ln, p_inv, sizing_mode="stretch_width"), sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    refresh()
    return layout, {"fit": fit, "refresh": refresh}
