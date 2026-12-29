"""Compare tab: two balls from the same start on a 1D landscape."""
import numpy as np
from bokeh.models import ColumnDataSource, Select, Slider, Button
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, error
from engine.landscapes import landscape_value_and_grad, X_DOMAIN
from engine.prediction import compare_outcome
from engine.checks import validate_settings

TAB = {"id": "compare", "title": "Compare", "order": 4}


def compare_tab_layout(engine, storage):
    landscape = Select(title="Landscape (bowl, plateau or bumpy)", value="bowl",
                       options=[("bowl", "Bowl"), ("plateau", "Plateau well"), ("bumpy", "Bumpy curve")])
    lr_a = Slider(title="Learning rate A", start=0.001, end=1.5, value=0.1, step=0.001)
    beta_a = Slider(title="Momentum A", start=0.0, end=0.99, value=0.0, step=0.01)
    lr_b = Slider(title="Learning rate B", start=0.001, end=1.5, value=0.1, step=0.001)
    beta_b = Slider(title="Momentum B", start=0.0, end=0.99, value=0.9, step=0.01)
    start = Slider(title="Start x", start=X_DOMAIN[0], end=X_DOMAIN[1], value=3.0, step=0.1)
    predict = Select(title="My guess: which ball reaches the minimum first", value="ball A",
                     options=["ball A", "ball B"])
    run_btn = Button(label="Run both and reveal", button_type="primary")
    reveal = status_div()

    grid = np.linspace(X_DOMAIN[0], X_DOMAIN[1], 401)
    land_src = ColumnDataSource(dict(x=grid, y=landscape_value_and_grad("bowl", grid)[0]))
    loss_a = ColumnDataSource(dict(step=[], loss=[]))
    loss_b = ColumnDataSource(dict(step=[], loss=[]))
    pos_a = ColumnDataSource(dict(x=[], y=[]))
    pos_b = ColumnDataSource(dict(x=[], y=[]))

    pl = figure(title="Loss versus step", x_axis_label="step", y_axis_label="loss",
                height=280, sizing_mode="stretch_width")
    draw_model(pl, loss_a, "step", "loss", "ball A loss")
    pl.line("step", "loss", source=loss_b, line_dash="dashed", color="#2ca02c", legend_label="ball B loss")

    pp = figure(title="Positions on the landscape", x_axis_label="x (position)",
                y_axis_label="f(x) (loss)", height=320, sizing_mode="stretch_width")
    pp.line("x", "y", source=land_src, color="#444444", line_width=2, legend_label="landscape")
    draw_points(pp, pos_a, "x", "y", "ball A positions")
    pp.scatter("x", "y", source=pos_b, color="#2ca02c", size=8, legend_label="ball B positions")

    def redraw_landscape():
        name = landscape.value
        f, _ = landscape_value_and_grad(name, grid)
        land_src.data = dict(x=grid, y=f)

    def run():
        name = landscape.value
        sa, msg_a = validate_settings(lr_a.value, beta_a.value, start.value, name)
        sb, msg_b = validate_settings(lr_b.value, beta_b.value, start.value, name)
        if sa["start"] is None:
            reveal.text = error(msg_a[-1])
            return
        ta, fa = engine.run_descent(name, sa["start"], sa["lr"], sa["beta"])
        tb, fb = engine.run_descent(name, sb["start"], sb["lr"], sb["beta"])
        loss_a.data = dict(step=ta["step"], loss=ta["loss"])
        loss_b.data = dict(step=tb["step"], loss=tb["loss"])
        pos_a.data = dict(x=ta["x"], y=ta["loss"])
        pos_b.data = dict(x=tb["x"], y=tb["loss"])
        oa, ob = compare_outcome(ta, fa), compare_outcome(tb, fb)
        reveal.text = ok(f"Ball A: {oa}; ball B: {ob}. Your guess was {predict.value}.")
        for msg in msg_a + msg_b:
            reveal.text = error(msg)

    run_btn.on_click(run)
    landscape.on_change("value", lambda attr, old, new: (redraw_landscape(), run()))
    redraw_landscape()
    run()

    def refresh():
        redraw_landscape()

    panel = control_panel(
        ("Landscape", [landscape]),
        ("Ball A", [lr_a, beta_a]),
        ("Ball B", [lr_b, beta_b]),
        ("Start", [start]),
        ("Predict", [predict]),
        ("Run", [run_btn, reveal]),
    )
    layout = tab_layout(panel, [pl, pp],
                        intro="Two balls start from the same point with different settings.")
    return layout, {"run": run, "refresh": refresh}
