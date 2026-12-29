"""Landscapes tab: plateau, local dip and narrow valley failures."""
import numpy as np
from bokeh.io import curdoc
from bokeh.models import ColumnDataSource, Select, Slider, Button, Div
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, error
from engine.landscapes import landscape_value_and_grad, X_DOMAIN, Y_DOMAIN
from engine.prediction import reveal_text
from engine.descent import CONVERGED_GRAD
from engine.checks import validate_settings

TAB = {"id": "landscapes", "title": "Landscapes", "order": 2}

FAILURE_TEXT = {
    "bumpy": "Bumpy: the start decides which dip the ball lands in.",
    "plateau": "Plateau: the slope is almost zero in the flat tail, so the ball stalls.",
    "valley": "Narrow valley: the ball zigzags across the steep direction and crawls along the floor.",
}

LANDSCAPE_OPTIONS = [("bumpy", "Bumpy curve"), ("plateau", "Plateau well"), ("valley", "Narrow valley (2D map)")]
OUTCOME_OPTIONS = ["converges", "crawls", "stalls", "diverges"]


def _landscape_verdict(traj, flags):
    """Verdict from the final gradient and position, so it matches the plotted ball.

    Converges only when the final gradient is essentially zero; otherwise the
    ball stopped on a slope (stalled) or is still moving (crawls). Diverges
    when the run blew up.
    """
    if flags.get("diverged"):
        return "diverges", ""
    final_gn = float(traj["grad_norm"][-1])
    if final_gn <= CONVERGED_GRAD:
        return "converges", ""
    if flags.get("stalled"):
        return "stalls", f" The ball stopped on a slope with final gradient {final_gn:.3g}, not at a minimum."
    return "crawls", f" The ball is still moving; final gradient {final_gn:.3g}."


def landscapes_tab_layout(engine, storage):
    landscape = Select(title="Landscape", value="bumpy", options=LANDSCAPE_OPTIONS)
    lr = Slider(title="Learning rate", start=0.001, end=1.5, value=0.05, step=0.001)
    start_x = Slider(title="Start x (or click the surface)", start=X_DOMAIN[0], end=X_DOMAIN[1],
                     value=-4.0, step=0.1)
    start_y = Slider(title="Start y (valley only)", start=Y_DOMAIN[0], end=Y_DOMAIN[1],
                     value=1.5, step=0.1, visible=False)
    predict = Select(title="My guess: converges, crawls, stalls or diverges", value="stalls",
                     options=list(OUTCOME_OPTIONS))
    run_btn = Button(label="Run and reveal", button_type="primary")
    step = Slider(title="Step (time cursor)", start=0, end=200, value=0, step=1)
    play_btn = Button(label="Play", button_type="default")
    guide = Div(text="")
    reveal = status_div()

    grid = np.linspace(X_DOMAIN[0], X_DOMAIN[1], 401)
    surf_src = ColumnDataSource(dict(x=[], y=[]))
    contour_src = ColumnDataSource(dict(x=[], y=[], z=[]))
    pos_src = ColumnDataSource(dict(x=[], y=[]))
    loss_src = ColumnDataSource(dict(step=[], loss=[]))
    marker_src = ColumnDataSource(dict(x=[], y=[]))
    last = {"traj": None}

    p = figure(title="Surface and ball", x_axis_label="x (position)", y_axis_label="f (loss)",
               height=360, sizing_mode="stretch_width", tools="tap,pan,wheel_zoom,reset")
    p.line("x", "y", source=surf_src, color="#444444", line_width=2, legend_label="landscape")
    draw_points(p, pos_src, "x", "y", "ball positions")
    p.scatter("x", "y", source=marker_src, color="#d62728", size=12, legend_label="time cursor")

    # 2D valley map: contour rings drawn as scatter of the level grid plus the ball on it.
    vm = figure(title="Narrow valley map (x and y)", x_axis_label="x", y_axis_label="y",
                height=360, sizing_mode="stretch_width", tools="tap,pan,wheel_zoom,reset",
                x_range=X_DOMAIN, y_range=Y_DOMAIN)
    vm.scatter("x", "y", source=contour_src, color="#aaaaaa", size=2, legend_label="valley level grid")
    vm.line("x", "y", source=pos_src, color="#1f77b4", line_width=2, legend_label="ball path")
    vm.scatter("x", "y", source=marker_src, color="#d62728", size=12, legend_label="time cursor")

    pl = figure(title="Loss versus step", x_axis_label="step", y_axis_label="loss",
                height=260, sizing_mode="stretch_width")
    draw_model(pl, loss_src, "step", "loss", "ball A loss")

    def redraw_surface():
        name = landscape.value
        if name == "valley":
            start_y.visible = True
            p.visible = False
            vm.visible = True
            xs = np.linspace(X_DOMAIN[0], X_DOMAIN[1], 81)
            ys = np.linspace(Y_DOMAIN[0], Y_DOMAIN[1], 61)
            xx, yy = np.meshgrid(xs, ys)
            f, _ = landscape_value_and_grad("valley", xx, yy)
            contour_src.data = dict(x=xx.ravel(), y=yy.ravel(), z=f.ravel())
        else:
            start_y.visible = False
            p.visible = True
            vm.visible = False
            f, _ = landscape_value_and_grad(name, grid)
            surf_src.data = dict(x=grid, y=f)
        guide.text = f"<p>{FAILURE_TEXT[name]}</p>"

    def run():
        name = landscape.value
        start = (start_x.value, start_y.value) if name == "valley" else start_x.value
        settings, messages = validate_settings(lr.value, 0.0, start, name)
        if settings["start"] is None:
            reveal.text = error(messages[-1])
            return
        traj, flags = engine.run_descent(name, settings["start"], settings["lr"], 0.0)
        last["traj"] = traj
        if name == "valley":
            pos_src.data = dict(x=traj["x"], y=traj["y"])
        else:
            pos_src.data = dict(x=traj["x"], y=traj["loss"])
        loss_src.data = dict(step=traj["step"], loss=traj["loss"])
        step.end = max(int(traj["step"][-1]), 1)
        step.value = 0
        outcome, detail = _landscape_verdict(traj, flags)
        msg = reveal_text(predict.value, outcome) + detail
        reveal.text = error(msg) if flags["diverged"] or flags["stalled"] else ok(msg)
        if messages:
            reveal.text = error(" ".join(messages))
        move_cursor()

    def move_cursor():
        t = last["traj"]
        if t is None:
            marker_src.data = dict(x=[], y=[])
            return
        i = min(int(step.value), len(t["x"]) - 1)
        if landscape.value == "valley":
            marker_src.data = dict(x=[t["x"][i]], y=[t["y"][i]])
        else:
            marker_src.data = dict(x=[t["x"][i]], y=[t["loss"][i]])

    def on_tap(event):
        if landscape.value == "valley":
            settings, messages = validate_settings(lr.value, 0.0, (event.x, event.y), "valley")
        else:
            settings, messages = validate_settings(lr.value, 0.0, event.x, landscape.value)
        if settings["start"] is None:
            reveal.text = error(messages[-1])
            return
        if landscape.value == "valley":
            start_x.value, start_y.value = settings["start"]
        else:
            start_x.value = settings["start"]
        reveal.text = ok("Start set. Press Run.")

    state = {"playing": None}

    def play_step():
        step.value = (int(step.value) + 1) % (int(step.end) + 1)

    def toggle_play():
        cb = state["playing"]
        if cb is None:
            state["playing"] = curdoc().add_periodic_callback(play_step, 100)
            play_btn.label = "Stop"
        else:
            curdoc().remove_periodic_callback(cb)
            state["playing"] = None
            play_btn.label = "Play"

    p.on_event("tap", on_tap)
    vm.on_event("tap", on_tap)
    run_btn.on_click(run)
    play_btn.on_click(toggle_play)
    landscape.on_change("value", lambda attr, old, new: redraw_surface())
    step.on_change("value", lambda attr, old, new: move_cursor())
    redraw_surface()

    def refresh():
        redraw_surface()

    panel = control_panel(
        ("Landscape", [landscape]),
        ("Ball A", [lr]),
        ("Start", [start_x, start_y]),
        ("Predict", [predict]),
        ("Run", [run_btn, reveal]),
        ("Play", [step, play_btn]),
    )
    layout = tab_layout(panel, [guide, p, vm, pl],
                        intro="Pick a landscape with a plateau, a local dip or a narrow valley, and click the surface.")
    return layout, {"run": run, "refresh": refresh, "play": toggle_play}
