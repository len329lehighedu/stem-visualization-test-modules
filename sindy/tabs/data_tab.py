"""Data tab: choose a system or CSV, set noise and split, see series and phase plots."""
import base64

import numpy as np
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, FileInput, Select, Slider, Span
from bokeh.plotting import figure

from engine.model import split_segments
from module_theme import control_panel, draw_points, error, ok, status_div, tab_layout

TAB = {"id": "data", "title": "Data", "order": 1}

SYSTEM_OPTIONS = [("van_der_pol", "Van der Pol (mu = 2)"),
                  ("damped_spring", "Damped spring"),
                  ("lorenz", "Lorenz"),
                  ("upload", "Uploaded CSV")]


def _empty():
    return dict(x=[], y=[])


def data_tab_layout(engine, storage):
    """Build the Data tab; returns (layout, actions)."""
    system = Select(title="System", value="van_der_pol", options=SYSTEM_OPTIONS)
    upload_file = FileInput(accept=".csv", title="Upload CSV")
    noise = Slider(title="Noise (% of each variable's std)", start=0, end=10, value=1, step=0.5)
    train_fraction = Slider(title="Training fraction", start=0.3, end=0.9, value=0.7, step=0.05)
    status = status_div()

    train_src = ColumnDataSource(_empty())
    val_src = ColumnDataSource(_empty())
    phase_src = ColumnDataSource(_empty())
    split_src = ColumnDataSource(dict(x=[0.0, 0.0], y=[0.0, 1.0]))

    p_series = figure(title="State against time", x_axis_label="time (s)",
                      y_axis_label="state value", sizing_mode="stretch_width", height=380)
    draw_points(p_series, train_src, "x", "y", "train")
    draw_points(p_series, val_src, "x", "y", "validation")
    p_series.add_layout(Span(location=0, dimension="height", line_color="#333", line_dash="dashed"))
    p_series.line("x", "y", source=split_src, line_color="#333", line_width=2,
                  legend_label="split")

    p_phase = figure(title="Phase portrait (first two states)", x_axis_label="first state",
                     y_axis_label="second state", width=400, height=380)
    draw_points(p_phase, phase_src, "x", "y", "data", label="Trajectory")

    def _current_data():
        if system.value == "upload":
            if storage.get("upload_error"):
                raise ValueError(storage["upload_error"])
            if "upload_data" not in storage:
                raise ValueError("Choose a CSV file to upload.")
            return storage["upload_data"]
        return engine.load_builtin(system.value, noise.value)

    def refresh():
        """Redraw the series and phase views for the current choice and split."""
        try:
            data = _current_data()
        except ValueError as exc:
            status.text = error(str(exc))
            return
        t, states = data["t"], data["states"]
        n = len(t)
        seg = split_segments(n, train_fraction.value)
        # Store the split with the run: the Discover tab fits on exactly these segments.
        data = {**data, "segments": seg}
        storage["data"] = data
        storage["train_fraction"] = float(train_fraction.value)
        t_train, s_train = t[slice(*seg["train"])], states[slice(*seg["train"]), 0]
        t_val, s_val = t[slice(*seg["validation"])], states[slice(*seg["validation"]), 0]
        train_src.data = dict(x=t_train.tolist(), y=s_train.tolist())
        val_src.data = dict(x=t_val.tolist(), y=s_val.tolist())
        split_src.data = dict(x=[float(t[seg["validation"][0]])] * 2,
                              y=[float(states[:, 0].min()), float(states[:, 0].max())])
        phase_src.data = dict(x=states[:, 0].tolist(),
                              y=(states[:, 1] if states.shape[1] > 1 else states[:, 0]).tolist())
        if float(np.ptp(states[:, 0])) == 0.0:
            status.text = ok("Data ready, but the first state is constant.")
        else:
            status.text = ok(f"Data ready: {n} samples, {states.shape[1]} states.")

    def upload_changed(attr, old, new):
        """Parse the chosen file; show a visible error on invalid input."""
        if not new:
            return
        try:
            raw = base64.b64decode(new)
            storage["upload_data"] = engine.load_upload(raw)
            storage.pop("upload_error", None)
            system.value = "upload"
        except ValueError as exc:
            storage.pop("upload_data", None)
            storage["upload_error"] = str(exc)
        except Exception as exc:  # decoding problems are shown, not raised
            storage["upload_error"] = f"Could not read the file: {exc}"
        refresh()

    def upload():
        """Read the chosen file (no-argument action); no file chosen means nothing to do."""
        try:
            value = upload_file.value
        except ValueError:  # Bokeh raises UnsetValueError until a file is chosen
            return
        upload_changed("value", None, value)

    def system_changed(attr, old, new):
        refresh()

    def noise_changed(attr, old, new):
        refresh()

    def split_changed(attr, old, new):
        refresh()

    system.on_change("value", system_changed)
    noise.on_change("value", noise_changed)
    train_fraction.on_change("value", split_changed)
    upload_file.on_change("value", upload_changed)

    refresh()

    panel = control_panel(
        ("1 System", [system, upload_file]),
        ("2 Noise", [noise]),
        ("3 Split", [train_fraction, status]),
    )
    main = column(p_series, sizing_mode="stretch_width")
    layout = tab_layout(panel, main, p_phase,
                        intro="Pick a system or upload a CSV, and set the noise. The dashed line marks the split: points left of it train the model, points right of it validate it.")
    return layout, {"refresh": refresh, "upload": upload}
