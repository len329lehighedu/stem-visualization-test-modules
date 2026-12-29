"""Stability tab: dt slider, meter, prediction, paired plates and max|T| history."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, DataTable, Div, Slider, TextInput, TableColumn
from bokeh.models.widgets.tables import NumberFormatter, StringFormatter
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, error

TAB = {"title": "Stability", "order": 2}


def _image(field, N):
    """One image row with the field as a 2-D array (N x N)."""
    arr = np.asarray(field, dtype=np.float64).reshape(N, N)
    return {"x": [0], "y": [0], "dw": [N - 1], "dh": [N - 1], "image": [arr]}


def _meter_rows(engine):
    m = engine.meter()
    return {"quantity": ["dt (s)", "dt_max (s)", "status"],
            "value": [m["dt"], m["dt_max"], "stable" if m["stable"] else "unstable"]}


def stability_tab_layout(engine, storage):
    """Build the stability tab; returns (layout, actions)."""
    status = status_div()
    dt_slider = Slider(start=-4, end=2, value=np.log10(engine.default_dt()), step=0.01,
                       title="Time step dt (s, log10)")
    meter_src = ColumnDataSource(_meter_rows(engine))
    meter = DataTable(source=meter_src, width=CONTROL_WIDTH, height=120, columns=[
        TableColumn(field="quantity", title="Quantity", formatter=StringFormatter()),
        TableColumn(field="value", title="Value", formatter=NumberFormatter(format="0.00e+0")),
    ])
    predict = TextInput(title="Predict: will this step size be stable? (yes / no)", value="")
    verdict = Div(text="")
    growth = Div(text="")
    run_pair = Button(label="Run both plates", button_type="success")
    pause_pair = Button(label="Pause both", button_type="warning")

    zeros = np.zeros((engine.N, engine.N))
    stable_src = ColumnDataSource(_image(zeros, engine.N))
    unstable_src = ColumnDataSource(_image(zeros, engine.N))
    hist_src = ColumnDataSource({"step": [0], "stable": [1.0], "unstable": [1.0]})

    fig_s = figure(sizing_mode="stretch_width", height=MAIN_HEIGHT, title="Stable plate")
    fig_s.image(image="image", x="x", y="y", dw="dw", dh="dh", palette="Blues256", source=stable_src)
    fig_u = figure(sizing_mode="stretch_width", height=MAIN_HEIGHT, title="Unstable plate")
    fig_u.image(image="image", x="x", y="y", dw="dw", dh="dh", palette="Reds256", source=unstable_src)
    fig_h = figure(sizing_mode="stretch_width", height=DIAGNOSTIC_HEIGHT, title="max |T| per step",
                   x_axis_label="step", y_axis_label="max |T|", y_axis_type="log")
    fig_h.line(x="step", y="stable", source=hist_src, color="#1f77b4", legend_label="stable")
    fig_h.line(x="step", y="unstable", source=hist_src, color="#d62728", legend_label="unstable")

    def _set_dt():
        engine.dt = float(10 ** dt_slider.value)
        engine.check(engine.dt)

    def refresh():
        try:
            _set_dt()
            meter_src.data = _meter_rows(engine)
            m = engine.meter()
            verdict.text = ("<p><b>Stable</b>: dt is below the limit.</p>" if m["stable"]
                            else "<p><b>Unstable</b>: dt is above the limit.</p>")
            status.text = ""
        except ValueError as exc:
            status.text = error(str(exc))

    def _push_pair():
        if engine.stable is None:
            return
        stable_src.data = _image(engine.stable.field, engine.N)
        unstable_src.data = _image(engine.unstable.field, engine.N)
        hs = engine.stable.max_history
        hu = engine.unstable.max_history
        n = min(len(hs), len(hu))
        hist_src.data = {"step": [int(s) for s, _ in hs[:n]],
                         "stable": [max(float(v), 1e-300) for _, v in hs[:n]],
                         "unstable": [max(float(v), 1e-300) for _, v in hu[:n]]}
        if engine.growth_ok():
            growth.text = ("<p><b>Unstable plate grew past 1e6 times its start: "
                           "the time step is too large.</b></p>")
        else:
            growth.text = (f"<p>Unstable plate growth so far: "
                           f"{engine.unstable.growth_factor():.3g} times its start.</p>")

    def do_run():
        # The slider callback already writes engine.dt; re-reading the slider here
        # would overwrite a dt set on the engine and run the wrong plate.
        # Pressing Run again continues the same run; only a changed dt restarts it,
        # otherwise growth could never accumulate past the first 50 steps.
        try:
            if engine.unstable is None or engine.unstable.dt != engine.dt:
                engine.setup(dt=engine.dt)
            engine.run_steps(50)
            _push_pair()
            meter_src.data = _meter_rows(engine)
            status.text = "Running both plates."
        except ValueError as exc:
            status.text = error(str(exc))

    def do_pause():
        status.text = "Paused."

    def on_predict(attr, old, new):
        m = engine.meter()
        answer = new.strip().lower()
        if answer in ("yes", "no"):
            correct = (answer == "yes") == m["stable"]
            verdict.text = "<p>Correct.</p>" if correct else "<p>Not quite: check the meter.</p>"

    dt_slider.on_change("value", lambda attr, old, new: refresh())
    predict.on_change("value", on_predict)
    run_pair.on_click(do_run)
    pause_pair.on_click(do_pause)

    # Run on the default dt so both plates and the growth curve draw on open.
    try:
        engine.setup(dt=engine.dt)
        engine.run_steps(50)
        _push_pair()
        meter_src.data = _meter_rows(engine)
    except ValueError as exc:
        status.text = error(str(exc))

    layout = row(
        column(section_label("Stability"), dt_slider, meter, predict, verdict,
               row(run_pair, pause_pair, sizing_mode="stretch_width"), status, width=CONTROL_WIDTH + 20),
        column(row(fig_s, fig_u, sizing_mode="stretch_width"), growth, section_label("Diagnostic"), fig_h,
               sizing_mode="stretch_width"),
        sizing_mode="stretch_width")
    actions = {"run_pair": do_run, "pause_pair": do_pause, "refresh": refresh}
    return layout, actions
