"""Mystery tab: a hidden-concentration titration; learner estimates the unknown."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Slider, TextInput
from bokeh.plotting import figure

from tabs._common import CURVE_DARK, EQ_RED, TITRANT_BLUE, set_status, status_div

TAB = {"title": "Mystery", "order": 5}


def _flat(values):
    """1-D list of floats for a ColumnDataSource column."""
    return [float(x) for x in np.ravel(np.asarray(values, dtype=float))]


def mystery_tab_layout(engine, storage):
    """Return (layout, actions).

    'new' starts a hidden run from a seed; 'submit' reveals the truth and the
    relative error (stored as storage["relative_error"]); 'refresh' redraws the
    readings and the estimated equivalence marker. The typed guess is mirrored
    into storage["guess_conc"]. The hidden concentration stays in the mystery
    module until submit.
    """
    status = status_div()
    new_btn = Button(label="New mystery run", button_type="primary")
    volume = Slider(title="Added titrant (mL)", start=0.0, end=12.5, step=0.05, value=0.0)
    guess = TextInput(title="Your concentration estimate (mol/L)", value="")
    submit_btn = Button(label="Submit and reveal", button_type="success")
    result = Div(text="", width=420)
    estimate_text = Div(text="", width=420)

    read_src = ColumnDataSource(data={"x": [], "y": []})
    eq_src = ColumnDataSource(data={"x": [], "y": []})
    cur_src = ColumnDataSource(data={"x": [], "y": []})

    fig = figure(height=440, sizing_mode="stretch_width", title="Measured pH (with read noise)",
                 x_axis_label="Added titrant (mL)", y_axis_label="pH",
                 tools="pan,wheel_zoom,reset,save")
    fig.scatter("x", "y", source=read_src, size=5, color=CURVE_DARK, alpha=0.6,
                legend_label="measured pH")
    fig.scatter("x", "y", source=eq_src, size=12, color=EQ_RED, marker="diamond",
                legend_label="estimated equivalence")
    fig.scatter("x", "y", source=cur_src, size=9, color=TITRANT_BLUE,
                legend_label="current volume")
    fig.legend.location = "bottom_right"

    state = storage.setdefault("mystery", {"run_id": None, "seed": 1})

    def _start(seed):
        run = engine.mystery_new(seed)
        state["run_id"] = run["run_id"]
        state["seed"] = seed
        volume.end = float(run["volume"][-1])
        fig.x_range.start = 0.0
        fig.x_range.end = float(run["volume"][-1])
        read_src.data = {"x": _flat(run["volume"]), "y": _flat(run["pH"])}

    def new():
        _start(int(state.get("seed", 1)) + 1)
        storage.pop("relative_error", None)
        result.text = "A new hidden run is ready. Add titrant and estimate its concentration."
        refresh()

    def refresh():
        if state.get("run_id") is None:
            _start(int(state.get("seed", 1)))
        run_id = state["run_id"]
        v_eq, c_est = engine.mystery_estimate(run_id)
        x, y = read_src.data["x"], read_src.data["y"]
        eq_src.data = {"x": [float(v_eq)], "y": [float(np.interp(v_eq, x, y))]}
        cur_src.data = {"x": [float(volume.value)], "y": [float(np.interp(volume.value, x, y))]}
        estimate_text.text = ("Estimated equivalence volume <b>%.2f mL</b>, giving "
                              "c = C<sub>t</sub> V<sub>eq</sub> / V<sub>a</sub> = %.4f mol/L."
                              % (v_eq, c_est))

    def submit():
        run_id = state.get("run_id")
        if run_id is None:
            set_status(status, ["Start a mystery run first."])
            return
        try:
            res = engine.mystery_submit(run_id, storage.get("guess_conc", ""))
        except ValueError as exc:
            set_status(status, [str(exc)])
            return
        set_status(status, [])
        storage["relative_error"] = res["relative_error"]
        result.text = ("True concentration: <b>%.4f mol/L</b>. Your estimate was off by "
                       "<b>%.2f %%</b>." % (res["truth"], 100.0 * res["relative_error"]))

    new_btn.on_click(new)
    submit_btn.on_click(submit)
    volume.on_change("value", lambda attr, old, new: refresh())
    guess.on_change("value", lambda attr, old, new: storage.__setitem__("guess_conc", new))

    controls = column(new_btn, volume, guess, submit_btn, estimate_text, result, status,
                      width=440)
    layout = row(controls, column(fig, sizing_mode="stretch_width"),
                 sizing_mode="stretch_width")
    actions = {"new": new, "submit": submit, "refresh": refresh}
    if state.get("run_id") is None:
        _start(int(state.get("seed", 1)))
    refresh()
    return layout, actions
