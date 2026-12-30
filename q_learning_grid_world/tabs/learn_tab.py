"""Learn tab: train and watch the reward and step curves and the grid at a logged episode."""
import numpy as np
from bokeh.models import ColumnDataSource, Select, Slider, Button, SingleIntervalTicker, LabelSet
from bokeh.plotting import figure

from engine import check_input, grid, oracle, policy
from module_theme import (control_panel, draw_points, error, ok, status_div,
                          tab_layout)

TAB = {"order": 10, "title": "Learn"}

# Arrow tips for each move, in plot coordinates. Rows grow downwards (the y axis is flipped),
# so "up" is a smaller row: dy is negative.
ARROW_OFFSET = {0: (0, -0.35), 1: (0, 0.35), 2: (-0.35, 0), 3: (0.35, 0)}


def _running_mean(x, width=20):
    """Moving average over up to `width` episodes; the window is centred."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    k = np.ones(min(width, x.size)) / min(width, x.size)
    return np.convolve(x, k, mode="same")


def _grid_data(layout, q):
    """Column data for the heatmap and arrows: one row per non-wall cell."""
    max_q, argmax = policy.best_move_grid(q, layout)
    rows, cols, vals, dirs, labels = [], [], [], [], []
    ax, ay, ex, ey = [], [], [], []
    for r in range(layout.height):
        for c in range(layout.width):
            if np.isnan(max_q[r, c]):
                continue
            rows.append(r)
            cols.append(c)
            vals.append(float(max_q[r, c]))
            labels.append(f"{max_q[r, c]:.2f}")
            dirs.append(int(argmax[r, c]))
            dx, dy = ARROW_OFFSET[int(argmax[r, c])]
            ax.append(c)
            ay.append(r)
            ex.append(c + dx)
            ey.append(r + dy)
    return dict(x=cols, y=rows, value=vals, label=labels, move=dirs), dict(x0=ax, y0=ay, x1=ex, y1=ey)


def _wall_data(layout):
    xs, ys = [], []
    for r in range(layout.height):
        for c in range(layout.width):
            if layout.cells[r][c] == grid.WALL:
                xs.append(c)
                ys.append(r)
    return dict(x=xs, y=ys)


def learn_tab_layout(engine, storage):
    """Build the Learn tab. Returns (layout, actions)."""
    preset = Select(title="Grid layout", value="corridor_trap",
                    options=list(grid.PRESET_NAMES))
    step_cost = Slider(title="Step cost (reward per move)", start=0.0, end=0.1,
                       value=0.04, step=0.01)
    alpha = Slider(title="Learning rate alpha", start=0.05, end=1.0, value=0.5, step=0.05)
    gamma = Slider(title="Discount gamma", start=0.0, end=0.99, value=0.95, step=0.01)
    epsilon = Slider(title="Exploration epsilon", start=0.0, end=1.0, value=0.2, step=0.05)
    n_episodes = Slider(title="Number of episodes", start=50, end=2000, value=500, step=50)
    snapshot = Slider(title="Episode shown in grid (logged every 10 episodes)",
                      start=10, end=500, value=500, step=10)
    train_btn = Button(label="Train", button_type="primary")
    status = status_div()

    grid_src = ColumnDataSource(dict(x=[], y=[], value=[], label=[], move=[]))
    arrow_src = ColumnDataSource(dict(x0=[], y0=[], x1=[], y1=[]))
    wall_src = ColumnDataSource(dict(x=[], y=[]))
    special = ColumnDataSource(dict(x=[], y=[], color=[]))
    reward_src = ColumnDataSource(dict(x=[], y=[], avg=[]))
    steps_src = ColumnDataSource(dict(x=[], y=[], avg=[]))
    marker_r = ColumnDataSource(dict(x=[], y=[]))
    marker_s = ColumnDataSource(dict(x=[], y=[]))
    # Two reference lines: the reward curve is compared with 0, the steps curve with the shortest path.
    ref_reward = ColumnDataSource(dict(x=[], y=[]))
    ref_steps = ColumnDataSource(dict(x=[], y=[]))

    gp = figure(title="Max Q per cell and best move", sizing_mode="stretch_width", height=420,
                x_axis_label="column", y_axis_label="row")
    gp.y_range.flipped = True
    # Grid cells are whole numbers: label every one of them, not fractions.
    gp.xaxis.ticker = SingleIntervalTicker(interval=1)
    gp.yaxis.ticker = SingleIntervalTicker(interval=1)
    gp.rect(x="x", y="y", width=1, height=1, source=grid_src,
            fill_color="#ffffff", line_color="#999999")
    gp.scatter(x="x", y="y", size=6, source=wall_src, color="#888888",
               marker="square", legend_label="wall")
    gp.scatter(x="x", y="y", size=18, source=special, color="color", marker="circle")
    gp.segment(x0="x0", y0="y0", x1="x1", y1="y1", source=arrow_src,
               line_color="#1f4e79", line_width=2)
    gp.add_layout(LabelSet(x="x", y="y", text="label", source=grid_src, text_align="center",
                           text_baseline="middle", y_offset=-14, text_font_size="11px"))

    rp = figure(title="Total reward per episode", sizing_mode="stretch_width", height=260,
                x_axis_label="episode", y_axis_label="total reward")
    draw_points(rp, reward_src, "x", "y", "reward")
    rp.line(x="x", y="avg", source=reward_src, line_color="#222222", line_width=2,
            legend_label="running average")
    rp.line(x="x", y="y", source=ref_reward, line_dash="dashed", line_color="#999999")
    rp.scatter(x="x", y="y", source=marker_r, size=12, color="#d62728",
               marker="diamond", legend_label="shown episode")

    sp = figure(title="Steps per episode", sizing_mode="stretch_width", height=260,
                x_axis_label="episode", y_axis_label="steps")
    draw_points(sp, steps_src, "x", "y", "steps")
    sp.line(x="x", y="avg", source=steps_src, line_color="#222222", line_width=2,
            legend_label="running average")
    sp.line(x="x", y="y", source=ref_steps, line_dash="dashed", line_color="#999999",
            legend_label="shortest path")
    sp.scatter(x="x", y="y", source=marker_s, size=12, color="#d62728",
               marker="diamond", legend_label="shown episode")
    sp.yaxis.ticker.desired_num_ticks = 6

    def _settings():
        return dict(alpha=alpha.value, gamma=gamma.value, epsilon=epsilon.value,
                    step_cost=step_cost.value, n_episodes=int(n_episodes.value))

    def _draw_special(layout):
        special.data = dict(
            x=[layout.goal[1], layout.trap[1]],
            y=[layout.goal[0], layout.trap[0]],
            color=["#2ca02c", "#d62728"])

    def _draw_snapshot(res, ep, layout):
        """Show the table logged at episode ep and mark that episode on both curves."""
        q = res.snapshots[ep]
        g, a = _grid_data(layout, q)
        grid_src.data = g
        arrow_src.data = a
        wall_src.data = _wall_data(layout)
        _draw_special(layout)
        marker_r.data = dict(x=[ep], y=[res.episode_reward[ep - 1]])
        marker_s.data = dict(x=[ep], y=[res.episode_steps[ep - 1]])

    def _draw_curves(res, layout, n):
        x = np.arange(1, n + 1)
        reward_src.data = dict(x=x, y=res.episode_reward, avg=_running_mean(res.episode_reward))
        steps_src.data = dict(x=x, y=res.episode_steps, avg=_running_mean(res.episode_steps))
        ref_reward.data = dict(x=[1, n], y=[0.0, 0.0])
        bfs = oracle.bfs_length(layout, layout.start)
        ref_steps.data = dict(x=[1, n], y=[bfs, bfs]) if bfs is not None else dict(x=[], y=[])

    def train():
        try:
            check_input.validate_settings(alpha.value, gamma.value, epsilon.value,
                                          step_cost.value, int(n_episodes.value))
            layout = grid.preset(preset.value)
            n = int(n_episodes.value)
            res = engine.train(layout, _settings(), seed=0)
            storage["layout_learn"] = layout
            storage["train"] = dict(key=(layout.name, alpha.value, gamma.value, epsilon.value,
                                         step_cost.value, n),
                                    result=res, layout=layout)
            _draw_curves(res, layout, n)
            # The slider only offers logged episodes; keep its value inside the trained range.
            snapshot.end = n
            if snapshot.value > n:
                snapshot.value = n  # its callback redraws the grid at n
            _draw_snapshot(res, int(snapshot.value), layout)
            status.text = ok(f"Trained {n} episodes on {layout.name}.")
        except ValueError as exc:
            status.text = error(str(exc))

    def refresh():
        stored = storage.get("train")
        if stored is None:
            layout = grid.preset(preset.value)
            _draw_special(layout)
            wall_src.data = _wall_data(layout)
            status.text = ok("Press Train to start learning.")
            return
        res, layout = stored["result"], stored["layout"]
        _draw_curves(res, layout, len(res.episode_reward))
        ep = int(snapshot.value)
        if ep not in res.snapshots:
            ep = max(res.snapshots)
        _draw_snapshot(res, ep, layout)

    def show_snapshot(attr, old, new):
        refresh()

    train_btn.on_click(train)
    snapshot.on_change("value", show_snapshot)
    refresh()

    panel = control_panel(
        ("Setup", [preset, step_cost]),
        ("Settings", [alpha, gamma, epsilon, n_episodes]),
        ("Watch", [snapshot]),
        ("Run", [train_btn, status]),
    )
    main = [gp]
    below = [rp, sp]
    return tab_layout(panel, main, *below,
                      intro="Train the agent and watch it improve episode by episode. "
                            "Each point is one episode; the line is the running average."), \
        {"train": train, "refresh": refresh}
