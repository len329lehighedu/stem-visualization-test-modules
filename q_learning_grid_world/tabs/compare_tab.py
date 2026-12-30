"""Compare tab: greedy run A versus explorer run B with the same seed."""
import numpy as np
from bokeh.models import ColumnDataSource, Select, Slider, Button
from bokeh.plotting import figure

from engine import check_input, experiment, grid, oracle, policy
from module_theme import control_panel, error, ok, status_div, tab_layout

TAB = {"order": 60, "title": "Compare"}


def _route_xy(route):
    return dict(x=[c for _, c in route["cells"]], y=[r for r, _ in route["cells"]])


def _stop_xy(route):
    """Where a route ends: the last cell, drawn with a marker (the goal, the trap or the step limit)."""
    r, c = route["cells"][-1]
    return dict(x=[c], y=[r], label=[route["outcome"]])


def compare_tab_layout(engine, storage):
    """Build the Compare tab. Returns (layout, actions)."""
    preset = Select(title="Grid layout", value="corridor_trap",
                    options=list(grid.PRESET_NAMES))
    step_cost = Slider(title="Step cost (reward per move)", start=0.0, end=0.1,
                       value=0.04, step=0.01)
    alpha = Slider(title="Learning rate alpha", start=0.05, end=1.0, value=0.5, step=0.05)
    gamma = Slider(title="Discount gamma", start=0.0, end=0.99, value=0.95, step=0.01)
    compare_eps = Slider(title="Exploration of run B", start=0.1, end=0.6, value=0.3, step=0.05)
    n_episodes = Slider(title="Number of episodes", start=50, end=2000, value=500, step=50)
    stage = Select(title="Routes shown after: early, mid or final episodes", value="final",
                   options=list(experiment.STAGES))
    compare_btn = Button(label="Run comparison", button_type="primary")
    status = status_div()

    curve_a = ColumnDataSource(dict(x=[], y=[]))
    curve_b = ColumnDataSource(dict(x=[], y=[]))
    ref = ColumnDataSource(dict(x=[], y=[]))
    cp = figure(title="Steps per episode: greedy (A) versus explorer (B)", sizing_mode="stretch_width",
                height=300, x_axis_label="episode", y_axis_label="steps")
    cp.line(x="x", y="y", source=curve_a, line_color="#1f4e79", line_width=2,
            legend_label="run A greedy, epsilon 0")
    cp.line(x="x", y="y", source=curve_b, line_color="#ff7f0e", line_width=2,
            legend_label="run B explorer")
    cp.line(x="x", y="y", source=ref, line_dash="dashed", line_color="#999999",
            legend_label="shortest path")

    grid_a = ColumnDataSource(dict(x=[], y=[]))
    grid_b = ColumnDataSource(dict(x=[], y=[]))
    stop_a = ColumnDataSource(dict(x=[], y=[], label=[]))
    stop_b = ColumnDataSource(dict(x=[], y=[], label=[]))
    walls = ColumnDataSource(dict(x=[], y=[]))
    special = ColumnDataSource(dict(x=[], y=[], color=[]))

    def _grid_plot(title, src, stop):
        g = figure(title=title, width=330, height=330, x_axis_label="column",
                   y_axis_label="row")
        g.y_range.flipped = True
        g.scatter(x="x", y="y", size=6, source=walls, color="#888888", marker="square")
        g.scatter(x="x", y="y", size=16, source=special, color="color", marker="circle")
        g.line(x="x", y="y", source=src, line_color="#1f4e79", line_width=3)
        g.scatter(x="x", y="y", size=14, source=stop, color="#d62728", marker="x",
                  line_width=3)
        return g

    ga = _grid_plot("Run A route (greedy)", grid_a, stop_a)
    gb = _grid_plot("Run B route (explorer)", grid_b, stop_b)

    def _show_layout(layout):
        special.data = dict(x=[layout.goal[1], layout.trap[1]], y=[layout.goal[0], layout.trap[0]],
                            color=["#2ca02c", "#d62728"])
        walls.data = dict(
            x=[c for r in range(layout.height) for c in range(layout.width)
               if layout.cells[r][c] == grid.WALL],
            y=[r for r in range(layout.height) for c in range(layout.width)
               if layout.cells[r][c] == grid.WALL])

    def _settings():
        return dict(alpha=alpha.value, gamma=gamma.value, epsilon=0.0,
                    step_cost=step_cost.value, n_episodes=int(n_episodes.value))

    def compare():
        try:
            check_input.validate_settings(alpha.value, gamma.value, compare_eps.value,
                                          step_cost.value, int(n_episodes.value))
            layout = grid.preset(preset.value)
            res = experiment.compare(layout, _settings(), compare_eps.value, 0, stage.value)
            storage["compare"] = dict(result=res, layout=layout)
            n = int(n_episodes.value)
            x = np.arange(1, n + 1)
            curve_a.data = dict(x=x, y=res["steps_a"])
            curve_b.data = dict(x=x, y=res["steps_b"])
            bfs = oracle.bfs_length(layout, layout.start)
            ref.data = dict(x=[1, n], y=[bfs, bfs]) if bfs is not None else dict(x=[], y=[])
            _show_layout(layout)
            grid_a.data = _route_xy(res["route_a"])
            grid_b.data = _route_xy(res["route_b"])
            stop_a.data = _stop_xy(res["route_a"])
            stop_b.data = _stop_xy(res["route_b"])
            status.text = ok(f"Compared at {stage.value} stage (episode {res['episode']}).")
        except ValueError as exc:
            status.text = error(str(exc))

    def refresh():
        stored = storage.get("compare")
        if stored is None:
            _show_layout(grid.preset(preset.value))
            return
        res, layout = stored["result"], stored["layout"]
        ep = experiment.stage_episode(stage.value, len(res["steps_a"]))
        _show_layout(layout)
        grid_a.data = _route_xy(res["route_a"])
        grid_b.data = _route_xy(res["route_b"])
        stop_a.data = _stop_xy(res["route_a"])
        stop_b.data = _stop_xy(res["route_b"])
        status.text = ok(f"Showing the {stage.value} stage (episode {ep}).")

    stage.on_change("value", lambda attr, old, new: refresh())
    compare_btn.on_click(compare)
    refresh()
    panel = control_panel(
        ("Setup", [preset, step_cost]),
        ("Settings", [alpha, gamma, compare_eps, n_episodes]),
        ("Routes", [stage]),
        ("Run", [compare_btn, status]),
    )
    return tab_layout(panel, [cp, ga, gb],
                      intro="Run a purely greedy agent (epsilon 0) and an explorer side by side, "
                            "with the same seed and settings."), \
        {"compare": compare, "refresh": refresh}
