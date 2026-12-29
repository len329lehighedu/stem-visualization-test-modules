"""Predict and check tab: compare a guessed direction with the computed leakage."""

from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Select, Slider, Button
from bokeh.plotting import figure

from engine.validate import validate_inputs
from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, section_label, status_div, ok, error
from tabs.style import COLORS

TAB = {"id": "predict", "title": "Predict and check", "order": 4}

START_DEPTH = 5.0
# The slider default must differ clearly from START_DEPTH so the comparison is real.
NEW_DEPTH_DEFAULT = 10.0


def predict_tab_layout(engine, storage):
    """Build the Predict tab. Returns (layout, actions)."""
    status = status_div()
    prediction = Select(title="I predict a deeper well makes the leakage ...",
                        options=["smaller", "larger", "unchanged"], value="smaller", width=CONTROL_WIDTH)
    depth = Slider(start=0.05, end=100.0, value=NEW_DEPTH_DEFAULT, step=0.05,
                   title="New well depth V0 (eV)", width=CONTROL_WIDTH)
    check = Button(label="Check my prediction", button_type="primary", width=CONTROL_WIDTH)

    width_fixed = 0.5
    bar_src = ColumnDataSource(data=dict(setting=["start depth", "new depth"], p_out=[0.0, 0.0]))
    predict_plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                          x_range=["start depth", "new depth"],
                          title="Outside probability before and after the change",
                          x_axis_label="depth setting", y_axis_label="outside probability P_out")
    predict_plot.vbar(x="setting", top="p_out", width=0.5, source=bar_src, color=COLORS["wave"])

    def p_out_at(V0):
        solution = storage.get((V0, width_fixed))
        if solution is None:
            solution = engine.solve(V0, width_fixed)
            storage[(V0, width_fixed)] = solution
        return engine.outside_probability(solution, 1)

    def compute_pair():
        """Return (V0_new, p_start, p_new) with the new depth validated."""
        V0, _, _ = validate_inputs(depth.value, width_fixed, 1)
        p_start = p_out_at(START_DEPTH)
        p_new = p_out_at(V0)
        return V0, p_start, p_new

    def show(V0, p_start, p_new):
        """Draw the two bars with an axis that fits both values."""
        bar_src.data = dict(setting=["start depth", "new depth"], p_out=[p_start, p_new])
        top = max(p_start, p_new)
        predict_plot.y_range.start = 0.0
        predict_plot.y_range.end = top * 1.2 if top > 0 else 1.0
        predict_plot.title.text = f"V0 = {START_DEPTH:.1f} eV vs V0 = {V0:.2f} eV"
        predict_plot.yaxis.axis_label = "outside probability P_out"
        predict_plot.xaxis.axis_label = "well depth setting"

    def refresh():
        """Redraw the start and new depth bars for the current slider value."""
        try:
            V0, p_start, p_new = compute_pair()
        except ValueError as exc:
            status.text = error(str(exc))
            return
        show(V0, p_start, p_new)
        status.text = ok(f"P_out is {p_start:.4f} at V0 = {START_DEPTH:.1f} eV and {p_new:.4f} at V0 = {V0:.2f} eV")

    def check_prediction():
        """Compare the chosen prediction with the computed change in P_out."""
        choice = prediction.value
        if not choice:
            status.text = error("Choose a prediction before checking")
            return
        try:
            V0, p_start, p_new = compute_pair()
        except ValueError as exc:
            status.text = error(str(exc))
            return
        if p_new < p_start * (1 - 1e-6):
            actual = "smaller"
        elif p_new > p_start * (1 + 1e-6):
            actual = "larger"
        else:
            actual = "unchanged"
        show(V0, p_start, p_new)
        if choice == actual:
            status.text = ok(f"Correct: the leakage is {actual}. P_out goes from {p_start:.4f} to {p_new:.4f}.")
        else:
            status.text = error(f"Not quite: the leakage is {actual}. P_out goes from {p_start:.4f} to {p_new:.4f}.")

    def train():
        refresh()

    def on_slider(attr, old, new):
        refresh()

    depth.on_change("value", on_slider)
    check.on_click(check_prediction)

    controls = column(section_label("Predict"), prediction, depth, check, status, width=CONTROL_WIDTH + 20)
    layout = row(
        controls,
        column(predict_plot, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    refresh()
    return layout, {"train": train, "refresh": refresh, "check": check_prediction}
