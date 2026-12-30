"""Values tab: learned value and best move in every cell."""
from bokeh.models import ColumnDataSource, Slider, Select, Button, LabelSet
from bokeh.plotting import figure

from engine import check_input, grid, policy
from module_theme import (control_panel, error, ok, status_div, tab_layout)

TAB = {"order": 20, "title": "Values"}


def values_tab_layout(engine, storage):
    """Build the Values tab. Returns (layout, actions)."""
    preset = Select(title="Grid layout", value="corridor_trap",
                    options=list(grid.PRESET_NAMES))
    step_cost = Slider(title="Step cost (reward per move)", start=0.0, end=0.1,
                       value=0.04, step=0.01)
    alpha = Slider(title="Learning rate alpha", start=0.05, end=1.0, value=0.5, step=0.05)
    gamma = Slider(title="Discount gamma", start=0.0, end=0.99, value=0.95, step=0.01)
    epsilon = Slider(title="Exploration epsilon", start=0.0, end=1.0, value=0.2, step=0.05)
    n_episodes = Slider(title="Number of episodes", start=50, end=2000, value=500, step=50)
    train_btn = Button(label="Train", button_type="primary")
    status = status_div()

    src = ColumnDataSource(dict(x=[], y=[], value=[], label=[], move=[]))
    arrows = ColumnDataSource(dict(x0=[], y0=[], x1=[], y1=[]))
    walls = ColumnDataSource(dict(x=[], y=[]))
    special = ColumnDataSource(dict(x=[], y=[], color=[]))

    p = figure(title="Max Q per cell and best move", sizing_mode="stretch_width", height=460,
               x_axis_label="column", y_axis_label="row")
    p.y_range.flipped = True
    p.rect(x="x", y="y", width=1, height=1, source=src, fill_color="#ffffff",
           line_color="#999999")
    p.scatter(x="x", y="y", size=6, source=walls, color="#888888", marker="square",
              legend_label="wall")
    p.scatter(x="x", y="y", size=18, source=special, color="color", marker="circle")
    p.segment(x0="x0", y0="y0", x1="x1", y1="y1", source=arrows, line_color="#1f4e79",
              line_width=2)
    p.add_layout(LabelSet(x="x", y="y", text="label", source=src, text_align="center",
                          text_baseline="middle", y_offset=-14, text_font_size="11px"))

    def train():
        try:
            check_input.validate_settings(alpha.value, gamma.value, epsilon.value,
                                          step_cost.value, int(n_episodes.value))
            layout = grid.preset(preset.value)
            res = engine.train(layout, dict(alpha=alpha.value, gamma=gamma.value,
                                            epsilon=epsilon.value, step_cost=step_cost.value,
                                            n_episodes=int(n_episodes.value)), seed=0)
            storage["values_layout"] = layout
            storage["train_values"] = res
            draw()
            status.text = ok(f"Trained {int(n_episodes.value)} episodes on {layout.name}.")
        except ValueError as exc:
            status.text = error(str(exc))

    def draw():
        res = storage.get("train_values")
        layout = storage.get("values_layout")
        if res is None or layout is None:
            layout = grid.preset(preset.value)
            walls.data = dict(x=[c for r in range(layout.height) for c in range(layout.width)
                                 if layout.cells[r][c] == grid.WALL],
                              y=[r for r in range(layout.height) for c in range(layout.width)
                                 if layout.cells[r][c] == grid.WALL])
            special.data = dict(x=[layout.goal[1], layout.trap[1]],
                                y=[layout.goal[0], layout.trap[0]],
                                color=["#2ca02c", "#d62728"])
            return
        max_q, argmax = policy.best_move_grid(res.Q, layout)
        rows, cols, vals, labels, moves, ax, ay, ex, ey = [], [], [], [], [], [], [], [], []
        d = {0: (0, -0.35), 1: (0, 0.35), 2: (-0.35, 0), 3: (0.35, 0)}
        for r in range(layout.height):
            for c in range(layout.width):
                if max_q[r, c] != max_q[r, c]:
                    continue
                rows.append(r)
                cols.append(c)
                vals.append(float(max_q[r, c]))
                labels.append(f"{max_q[r, c]:.2f}")
                moves.append(int(argmax[r, c]))
                dx, dy = d[int(argmax[r, c])]
                ax.append(c)
                ay.append(r)
                ex.append(c + dx)
                ey.append(r + dy)
        src.data = dict(x=cols, y=rows, value=vals, label=labels, move=moves)
        arrows.data = dict(x0=ax, y0=ay, x1=ex, y1=ey)
        walls.data = dict(x=[c for r in range(layout.height) for c in range(layout.width)
                             if layout.cells[r][c] == grid.WALL],
                          y=[r for r in range(layout.height) for c in range(layout.width)
                             if layout.cells[r][c] == grid.WALL])
        special.data = dict(x=[layout.goal[1], layout.trap[1]],
                            y=[layout.goal[0], layout.trap[0]],
                            color=["#2ca02c", "#d62728"])

    def refresh():
        draw()

    train_btn.on_click(train)
    refresh()
    panel = control_panel(
        ("Setup", [preset, step_cost]),
        ("Settings", [alpha, gamma, epsilon, n_episodes]),
        ("Run", [train_btn, status]),
    )
    return tab_layout(panel, [p],
                      intro="See the learned value and best move in every cell. Walls show nothing."), \
        {"train": train, "refresh": refresh}
