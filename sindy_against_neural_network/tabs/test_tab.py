"""Test tab: simulate a fitted run from a chosen start and compare with the truth or the held-out data."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Select, Slider, TextInput
from bokeh.plotting import figure

from engine import systems
from engine.check_datafile import MAX_STATES
from engine.metrics import state_rmse
from tabs.controls_state import (run_options, has_truth, start_point, start_ranges, is_measured_start,
                                 start_text, run_text)
from tabs.state_plot import COLORS, StateLines

CONTROL_WIDTH = 360
MAIN_HEIGHT = 380
DIAG_HEIGHT = 320
SIM_T_MAX = 40.0
NO_RUN = "<b>No fitted run selected.</b> Fit a model on the Train tab first."


def test_tab_layout(engine, storage):
    """Build the Test tab. Returns (layout, actions) with 'simulate' and 'refresh' no-argument functions."""
    run_select = Select(title="Fitted run", value="", options=[], width=CONTROL_WIDTH)
    starts = [Slider(start=-3.0, end=3.0, value=0.0, step=0.05, title="Initial x%d" % (k + 1),
                     width=CONTROL_WIDTH, visible=k < 2) for k in range(MAX_STATES)]
    sim_btn = Button(label="Simulate", button_type="primary", width=CONTROL_WIDTH)
    rmse_box = TextInput(title="RMSE", value="", disabled=True, width=CONTROL_WIDTH)
    msg = Div(text="Pick a fitted run, set the starting point, press Simulate.", width=CONTROL_WIDTH)

    traj = figure(title="Trajectories", height=MAIN_HEIGHT, sizing_mode="stretch_width",
                  x_axis_label="t", y_axis_label="state value")
    lines = StateLines(traj, "run")

    phase_src = ColumnDataSource(data=dict(x1t=[], x2t=[], x1p=[], x2p=[]))
    phase = figure(title="Phase plane", height=DIAG_HEIGHT, sizing_mode="stretch_width",
                   x_axis_label="x1", y_axis_label="x2")
    phase.line("x1t", "x2t", source=phase_src, legend_label="truth", color=COLORS[0])
    phase.line("x1p", "x2p", source=phase_src, legend_label="run", color=COLORS[1], line_dash="dashed")

    def update_options():
        """Refresh run choices from storage (called on tab activation and after fitting)."""
        opts = run_options(storage)
        run_select.options = opts if opts else [("", "no runs yet")]
        if run_select.value not in [v for v, _ in opts]:
            run_select.value = opts[0][0] if opts else ""

    def _set_start(run):
        """Give the run one slider per state, at a start and in a range that suit it."""
        x0, ranges = start_point(run), start_ranges(run)
        for k, slider in enumerate(starts):
            if k < x0.size:
                low, high = ranges[k]
                slider.update(title="Initial " + run["state_names"][k], start=low, end=high,
                              step=(high - low) / 200, value=float(x0[k]), visible=True)
            else:
                slider.visible = False

    def _clear(why, text):
        """Take the last result away, so that no curve is left that belongs to something else."""
        lines.clear("Trajectories: " + why)
        phase_src.data = dict(x1t=[], x2t=[], x1p=[], x2p=[])
        rmse_box.value = "n/a"
        msg.text = text

    def simulate():
        """Simulate the selected run from the chosen start and replace every output."""
        run = storage["runs"].get(run_select.value)
        if run is None:
            _clear("no run selected", NO_RUN)
            return
        names = run["state_names"]
        x0 = np.array([s.value for s in starts[:len(names)]], dtype=float)
        # Uploads have no true system: the run covers the held-out measurements, at their own times.
        t = np.linspace(0.0, SIM_T_MAX, 4001) if has_truth(run) else np.asarray(run["t_val"], dtype=float)
        status, pred = engine.simulate(run, x0, t)
        if status != "ok":
            _clear("%s %s from this start" % (run["run_id"], status),
                   "<b>Simulation %s.</b> %s did not stay finite from this start. Move the start, "
                   "or fit again with a lower degree or a higher threshold." % (status, run["run_id"]))
            return
        if has_truth(run):
            ref, ref_label = systems.integrate_clean(run["system"], x0, t), "truth"
            rmse_box.value = "%.4g" % state_rmse(pred, ref)
            msg.text = "Comparison is against the true system, from the same start."
            if run["system"] == "lorenz":
                msg.text += (" Lorenz is chaotic: the smallest difference in a coefficient grows, so the "
                             "curves part after a while even for a good fit.")
        else:
            ref, ref_label = np.asarray(run["observed_val"], dtype=float), "data"
            if is_measured_start(run, x0):
                rmse_box.value = "%.4g" % state_rmse(pred, ref)
                msg.text = "Comparison is against the held-out data, from its first measurement."
            else:
                rmse_box.value = "n/a"
                msg.text = ("The start is not the first held-out measurement (%s), so the run and the data are "
                            "two different trajectories and get no RMSE." % start_text(start_point(run)))
        lines.show("Trajectories: " + run_text(run, x0), names, t, pred, ref, ref_label)
        second = min(1, len(names) - 1)
        phase.xaxis.axis_label, phase.yaxis.axis_label = names[0], names[second]
        phase.legend[0].items[0].label = {"value": ref_label}
        phase_src.data = dict(x1t=ref[:, 0], x2t=ref[:, second], x1p=pred[:, 0], x2p=pred[:, second])

    def on_select_change(attr, old, new):
        """Another run: its own start, and its result in place of the last one."""
        run = storage["runs"].get(new)
        if run is not None:
            _set_start(run)
        simulate()

    run_select.on_change("value", on_select_change)
    sim_btn.on_click(lambda: simulate())
    update_options()

    controls = column(run_select, *starts, sim_btn, rmse_box, msg, width=CONTROL_WIDTH + 20)
    layout = column(row(controls, traj, sizing_mode="stretch_width", spacing=20),
                    row(phase, sizing_mode="stretch_width"),
                    sizing_mode="stretch_width")
    return layout, {"simulate": simulate, "refresh": update_options}
