"""Temperature tab: Arrhenius rate constant and the ln k against 1/T plot."""
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error
from engine.kinetics import rate_curve, span_end
from engine.arrhenius import rate_constant, arrhenius_fit
from engine.validate import validate_inputs

TAB = {"id": "arrhenius", "title": "Temperature", "order": 30}

DEFAULT_A0 = 1.0


def arrhenius_tab_layout(engine, storage):
    """Build the temperature tab. Returns (layout, actions)."""
    temp = Slider(start=250, end=400, value=300, step=1,
                  title="Temperature T (K)", width=CONTROL_WIDTH)
    ea = Slider(start=10, end=150, value=50, step=1,
                title="Activation energy Ea (kJ/mol)", width=CONTROL_WIDTH)
    lnA = Slider(start=4, end=12, value=8, step=0.1,
                 title="Pre-exponential factor log10(A) (s^-1)", width=CONTROL_WIDTH)
    status = status_div()

    decay_src = ColumnDataSource(data=dict(t=[], a=[]))
    arr_pts = ColumnDataSource(data=dict(inv_t=[], ln_k=[]))
    arr_fit = ColumnDataSource(data=dict(inv_t=[], ln_k=[]))

    decay = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                   title="First-order decay at the current temperature",
                   x_axis_label="time (s)", y_axis_label="[A] (mol/L)")
    decay.line(x="t", y="a", source=decay_src, line_width=2, color="#2ca02c",
               legend_label="first order at current T")
    decay.legend.location = "top_right"

    arr = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                 title="Arrhenius plot: ln k against 1/T",
                 x_axis_label="1/T (1/K)", y_axis_label="ln k")
    arr.scatter(x="inv_t", y="ln_k", source=arr_pts, size=8, color="#1f77b4",
                legend_label="k at six temperatures")
    arr.line(x="inv_t", y="ln_k", source=arr_fit, line_width=2, color="#d62728",
             legend_label="fit")
    arr.legend.location = "top_right"

    def refresh():
        T = float(temp.value)
        Ea = float(ea.value)
        A = 10.0 ** float(lnA.value)
        try:
            validate_inputs(temperature=T, activation_energy=Ea, preexponential=A)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        k = rate_constant(T, Ea, A)
        t_end = span_end(1, DEFAULT_A0, k)
        t, a = rate_curve(1, DEFAULT_A0, k, t_end)
        decay_src.data = dict(t=t, a=a)
        fit = arrhenius_fit(Ea, A)
        arr_pts.data = dict(inv_t=fit["inv_t"], ln_k=fit["ln_k"])
        xs = [min(fit["inv_t"]), max(fit["inv_t"])]
        ys = [fit["intercept"] + fit["slope"] * x for x in xs]
        arr_fit.data = dict(inv_t=xs, ln_k=ys)
        status.text = ok(f"k = {k:.4g} s^-1 at {T:.0f} K; fitted Ea = {fit['ea_kj']:.2f} kJ/mol.")

    temp.on_change("value", lambda attr, old, new: refresh())
    ea.on_change("value", lambda attr, old, new: refresh())
    lnA.on_change("value", lambda attr, old, new: refresh())

    layout = row(
        column(temp, ea, lnA, status, width=CONTROL_WIDTH + 20),
        column(decay, section_label("Arrhenius plot"), arr, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    refresh()
    return layout, {"refresh": refresh}
