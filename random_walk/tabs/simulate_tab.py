"""Simulate tab: walker cloud, highlighted paths and position histogram."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Slider, Span
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, COLORS, section_label, status_div, ok, error
from engine.check_input import validate_sliders

TAB = {"title": "Simulate", "order": 1}
N_STEPS = 200
SEED = 42
HIGHLIGHT = 3


def simulate_tab_layout(engine, storage):
    """Build the simulate tab; return (layout, actions)."""
    state = {"t": 0, "positions": None, "n": 1000, "s": 1.0}

    n_slider = Slider(start=10, end=5000, value=1000, step=10, title="Number of walkers", width=CONTROL_WIDTH)
    s_slider = Slider(start=0.1, end=5.0, value=1.0, step=0.1, title="Step size", width=CONTROL_WIDTH)
    speed_slider = Slider(start=1, end=60, value=10, step=1,
                          title="Animation speed (steps per second)", width=CONTROL_WIDTH)
    play_btn = Button(label="Play", width=CONTROL_WIDTH // 2)
    pause_btn = Button(label="Pause", width=CONTROL_WIDTH // 2)
    step_btn = Button(label="Step", width=CONTROL_WIDTH // 2)
    reset_btn = Button(label="Reset", width=CONTROL_WIDTH // 2)
    status = status_div()

    cloud_src = ColumnDataSource(data={"x": [], "y": []})
    path_src = ColumnDataSource(data={"t": [], "p1": [], "p2": [], "p3": [], "rms": []})
    hist_src = ColumnDataSource(data={"left": [], "right": [], "top": []})
    density_src = ColumnDataSource(data={"x": [], "y": []})

    cloud = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Walker cloud",
                   x_axis_label="position", y_axis_label="walker index")
    cloud.scatter("x", "y", source=cloud_src, size=3, alpha=0.5, color=COLORS["train"],
                  legend_label="walkers")
    cloud.add_layout(Span(location=0, dimension="height", line_color="black", line_dash="dashed"))

    paths = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width", title="Single paths and crowd RMS",
                   x_axis_label="t (steps)", y_axis_label="position")
    paths.line("t", "p1", source=path_src, color=COLORS["train"], legend_label="highlighted path 1")
    paths.line("t", "p2", source=path_src, color="#7a3db8", legend_label="highlighted path 2")
    paths.line("t", "p3", source=path_src, color="#2a9d8f", legend_label="highlighted path 3")
    paths.line("t", "rms", source=path_src, color="black", line_dash="dashed", legend_label="crowd RMS")

    hist = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width", title="Position histogram",
                  x_axis_label="position", y_axis_label="count")
    hist.quad(left="left", right="right", bottom=0, top="top", source=hist_src,
              color=COLORS["train"], alpha=0.6, legend_label="histogram")
    hist.line("x", "y", source=density_src, color="black", line_dash="dashed",
              legend_label="Gaussian density")

    def _simulate():
        """Run the seeded simulation for the current slider values."""
        n = int(n_slider.value)
        s = float(s_slider.value)
        positions = engine.simulate(n, s, N_STEPS, SEED)
        state.update({"positions": positions, "n": n, "s": s})
        return positions

    def _draw():
        """Redraw all three plots at the current time index."""
        positions = state["positions"]
        t = state["t"]
        s = state["s"]
        at_t = positions[:, t]
        cloud_src.data = {"x": at_t.tolist(), "y": np.arange(at_t.size).tolist()}
        idx = np.linspace(0, positions.shape[0] - 1, HIGHLIGHT + 2)[1:-1].astype(int)
        rms = engine.rms_spread(positions)
        path_src.data = {
            "t": np.arange(t + 1).tolist(),
            "p1": positions[idx[0], :t + 1].tolist(),
            "p2": positions[idx[1], :t + 1].tolist(),
            "p3": positions[idx[2], :t + 1].tolist(),
            "rms": rms[:t + 1].tolist(),
        }
        if t > 0:
            bin_width = 2 * s
            counts, edges, density = engine.histogram(at_t, s, bin_width, t)
            hist_src.data = {"left": edges[:-1].tolist(), "right": edges[1:].tolist(),
                             "top": counts.tolist()}
            centres = 0.5 * (edges[:-1] + edges[1:])
            density_src.data = {"x": centres.tolist(), "y": density.tolist()}
        else:
            hist_src.data = {"left": [], "right": [], "top": []}
            density_src.data = {"x": [], "y": []}
        status.text = ok(f"Time t = {t} steps, {at_t.size} walkers.")

    def _validate():
        """Return True if the sliders are valid; show a message otherwise."""
        try:
            validate_sliders(n_slider.value, s_slider.value, speed_slider.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return False
        return True

    def refresh():
        """Re-simulate when sliders change and redraw at the current time."""
        if not _validate():
            return
        if state["positions"] is None or int(n_slider.value) != state["n"] or float(s_slider.value) != state["s"]:
            _simulate()
            state["t"] = min(state["t"], N_STEPS)
        # Publish the run on every refresh so other tabs can read it even after storage was cleared.
        storage["simulate"] = {"positions": state["positions"], "n": state["n"], "s": state["s"], "seed": SEED}
        _draw()

    def play_tick():
        """Advance one time unit during playback, stopping at the end."""
        if state["positions"] is None:
            refresh()
        if state["t"] < N_STEPS:
            state["t"] += 1
            _draw()
        else:
            _stop()

    handle = {"cb": None}

    def _stop():
        """Stop the periodic playback callback if running."""
        if handle["cb"] is not None:
            curdoc_obj().remove_periodic_callback(handle["cb"])
            handle["cb"] = None

    def play():
        """Start periodic playback at animation_speed steps per second."""
        if not _validate():
            return
        refresh()
        if handle["cb"] is None:
            period = int(1000 / float(speed_slider.value))
            handle["cb"] = curdoc_obj().add_periodic_callback(play_tick, period)

    def pause():
        """Stop playback without changing the time index."""
        _stop()

    def step():
        """Advance exactly one time unit."""
        refresh()
        if state["t"] < N_STEPS:
            state["t"] += 1
        _draw()

    def reset():
        """Return all walkers to the origin at t=0."""
        _stop()
        state["t"] = 0
        refresh()
        _draw()

    play_btn.on_click(play)
    pause_btn.on_click(pause)
    step_btn.on_click(step)
    reset_btn.on_click(reset)
    n_slider.on_change("value", lambda attr, old, new: refresh())
    s_slider.on_change("value", lambda attr, old, new: refresh())
    speed_slider.on_change("value", lambda attr, old, new: None)

    controls = column(
        section_label("Controls"), n_slider, s_slider, speed_slider,
        row(play_btn, pause_btn, sizing_mode="stretch_width"), row(step_btn, reset_btn, sizing_mode="stretch_width"), status,
        width=CONTROL_WIDTH + 20,
    )
    main = column(
        cloud,
        section_label("Paths and histogram"),
        row(paths, hist, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    layout = row(controls, main, sizing_mode="stretch_width")
    return layout, {"play": play, "pause": pause, "step": step, "reset": reset, "refresh": refresh}


def curdoc_obj():
    """Return the current Bokeh document."""
    from bokeh.io import curdoc
    return curdoc()
