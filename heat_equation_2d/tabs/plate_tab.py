"""Plate tab: place hot spots, play, pause and single-step."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Select, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, section_label, status_div, error

TAB = {"title": "Plate", "order": 1}


def _field_source(field, N):
    """One image row: the field as a 2-D array, so BokehJS can draw it."""
    arr = np.asarray(field, dtype=np.float64).reshape(N, N)
    return {"x": [0], "y": [0], "dw": [N - 1], "dh": [N - 1],
            "image": [arr]}


def plate_tab_layout(engine, storage):
    """Build the plate tab; returns (layout, actions)."""
    status = status_div()
    # Start from the default pattern, not an empty plate (an empty plate is a degenerate start).
    if not engine.spots:
        engine.use_preset("centre")
    source = ColumnDataSource(_field_source(engine.initial_field(), engine.N))
    fig = figure(sizing_mode="stretch_width", height=MAIN_HEIGHT,
                 title="Plate temperature", x_axis_label="x index",
                 y_axis_label="y index", tools="tap")
    fig.image(image="image", x="x", y="y", dw="dw", dh="dh",
              palette="Turbo256", source=source)
    fig.x_range.bounds = (-0.5, engine.N - 0.5)
    fig.y_range.bounds = (-0.5, engine.N - 0.5)

    temp = Slider(start=10, end=500, value=100, step=10,
                  title="Spot temperature (K above ambient)")
    radius = Slider(start=0.02, end=0.2, value=0.05, step=0.01,
                    title="Spot radius (fraction of side)")
    preset = Select(title="Ready-made pattern", value="centre",
                    options=["centre", "two spots", "ring"])
    play = Button(label="Play", button_type="success")
    pause = Button(label="Pause", button_type="warning")
    step_btn = Button(label="Single step")
    reset = Button(label="Reset spots", button_type="danger")

    def _push_field():
        field = engine.stable.field if False else engine.unstable.field if engine.unstable else engine.initial_field()
        source.data = _field_source(field, engine.N)

    def _apply_controls():
        engine.spot_temperature = float(temp.value)
        engine.spot_radius = float(radius.value)

    def refresh():
        engine.ensure_setup()
        _push_field()

    def on_tap(event):
        try:
            _apply_controls()
            x = event.x / (engine.N - 1)
            y = event.y / (engine.N - 1)
            engine.add_hot_spot(min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))
            engine.setup(spots=engine.spots)
            _push_field()
            status.text = "Spot placed."
        except ValueError as exc:
            status.text = error(str(exc))

    def do_play():
        try:
            _apply_controls()
            engine.ensure_setup()
            engine.run_steps(50)
            _push_field()
            status.text = "Running."
        except ValueError as exc:
            status.text = str(exc)

    def do_pause():
        status.text = "Paused."

    def do_step():
        try:
            _apply_controls()
            engine.ensure_setup()
            engine.single_step()
            _push_field()
            status.text = f"Step {engine.unstable.step_count} done."
        except ValueError as exc:
            status.text = str(exc)

    def do_reset():
        engine.clear_spots()
        engine.reset()
        _push_field()
        status.text = "Spots cleared."

    def on_preset(attr, old, new):
        engine.use_preset(new)
        engine.setup(spots=engine.spots)
        _push_field()

    fig.on_event("tap", on_tap)
    preset.on_change("value", on_preset)
    play.on_click(do_play)
    pause.on_click(do_pause)
    step_btn.on_click(do_step)
    reset.on_click(do_reset)

    intro = Div(text="<p>Click the plate to place hot spots, then press play.</p>")
    controls = column(intro, section_label("Controls"), temp, radius, preset,
                      row(play, pause, sizing_mode="stretch_width"), row(step_btn, reset, sizing_mode="stretch_width"), status,
                      width=CONTROL_WIDTH + 20)
    layout = row(controls, column(fig, sizing_mode="stretch_width"),
                 sizing_mode="stretch_width")
    actions = {"play": do_play, "pause": do_pause, "step": do_step,
               "reset": do_reset, "refresh": refresh}
    return layout, actions


from module_theme import error  # noqa: E402

TAB_FIELD_KEY = "plate_field"
