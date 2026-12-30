"""Walk tab: click a free cell to set the start, then animate the greedy path."""
from bokeh.models import ColumnDataSource, Select, Slider, Button, DataTable, TableColumn
from bokeh.plotting import figure

from engine import check_input, grid, policy, qlearn
from module_theme import control_panel, error, ok, status_div, tab_layout

TAB = {"order": 50, "title": "Walk"}
ACTION_NAMES = ["up", "down", "left", "right"]
WALK_STEP_MS = 400


def walk_tab_layout(engine, storage):
    """Build the Walk tab. Returns (layout, actions)."""
    preset = Select(title="Grid layout", value="corridor_trap",
                    options=list(grid.PRESET_NAMES))
    step_cost = Slider(title="Step cost (reward per move)", start=0.0, end=0.1,
                       value=0.04, step=0.01)
    alpha = Slider(title="Learning rate alpha", start=0.05, end=1.0, value=0.5, step=0.05)
    gamma = Slider(title="Discount gamma", start=0.0, end=0.99, value=0.95, step=0.01)
    epsilon = Slider(title="Exploration epsilon", start=0.0, end=1.0, value=0.2, step=0.05)
    train_btn = Button(label="Train", button_type="primary")
    walk_btn = Button(label="Walk")
    status = status_div()

    bg = ColumnDataSource(dict(x=[], y=[], value=[]))
    walls = ColumnDataSource(dict(x=[], y=[]))
    special = ColumnDataSource(dict(x=[], y=[], color=[]))
    path_src = ColumnDataSource(dict(x=[], y=[]))
    start_src = ColumnDataSource(dict(x=[], y=[]))
    agent_src = ColumnDataSource(dict(x=[], y=[]))
    log = ColumnDataSource(dict(move=[], cell=[], action=[], outcome=[]))

    p = figure(title="Greedy path from the chosen start", sizing_mode="stretch_width", height=460,
               x_axis_label="column", y_axis_label="row")
    p.y_range.flipped = True
    p.rect(x="x", y="y", width=1, height=1, source=bg, fill_color="#ffffff",
           line_color="#999999")
    p.scatter(x="x", y="y", size=6, source=walls, color="#888888", marker="square")
    p.scatter(x="x", y="y", size=18, source=special, color="color", marker="circle")
    p.line(x="x", y="y", source=path_src, line_color="#1f4e79", line_width=3)
    p.square(x="x", y="y", size=20, source=start_src, fill_alpha=0, line_color="#222222",
             line_width=3)
    p.scatter(x="x", y="y", size=14, source=agent_src, color="#ff7f0e", marker="circle")

    cols = [TableColumn(field="move", title="Move"), TableColumn(field="cell", title="Cell (row, col)"),
            TableColumn(field="action", title="Action"), TableColumn(field="outcome", title="Outcome")]
    log_table = DataTable(source=log, columns=cols, width=560, height=240)

    state = {"layout": None, "res": None, "route": None, "idx": 0, "cb": None,
             "start": None}

    def _settings():
        return dict(alpha=alpha.value, gamma=gamma.value, epsilon=epsilon.value,
                    step_cost=step_cost.value, n_episodes=500)

    def _show_layout(layout):
        state["layout"] = layout
        special.data = dict(x=[layout.goal[1], layout.trap[1]], y=[layout.goal[0], layout.trap[0]],
                            color=["#2ca02c", "#d62728"])
        walls.data = dict(
            x=[c for r in range(layout.height) for c in range(layout.width)
               if layout.cells[r][c] == grid.WALL],
            y=[r for r in range(layout.height) for c in range(layout.width)
               if layout.cells[r][c] == grid.WALL])
        bg.data = dict(x=[], y=[], value=[])

    def _draw_bg():
        res, layout = state["res"], state["layout"]
        if res is None:
            return
        max_q, _ = policy.best_move_grid(res.Q, layout)
        rows, cols, vals = [], [], []
        for r in range(layout.height):
            for c in range(layout.width):
                if max_q[r, c] == max_q[r, c]:
                    rows.append(r)
                    cols.append(c)
                    vals.append(float(max_q[r, c]))
        bg.data = dict(x=cols, y=rows, value=vals)

    def _draw_route(start):
        state["start"] = start
        start_src.data = dict(x=[start[1]], y=[start[0]])
        res, layout = state["res"], state["layout"]
        if res is None:
            status.text = ok("Train first, then click a cell.")
            return
        route = policy.greedy_path(res.Q, layout, start)
        state["route"] = route
        path_src.data = dict(x=[c for _, c in route["cells"]], y=[r for r, _ in route["cells"]])
        n = len(route["actions"])
        last = n - 1
        # Intermediate moves are still moving; only the final row carries how the walk ended.
        log.data = dict(
            move=list(range(n)),
            cell=[f"({r}, {c})" for r, c in route["cells"][:-1]],
            action=[ACTION_NAMES[a] for a in route["actions"]],
            outcome=[route["outcome"] if i == last else "moving" for i in range(n)])
        agent_src.data = dict(x=[start[1]], y=[start[0]])
        state["idx"] = 0

    def train():
        try:
            check_input.validate_settings(alpha.value, gamma.value, epsilon.value,
                                          step_cost.value, 500)
            layout = grid.preset(preset.value)
            res = engine.train(layout, _settings(), seed=0)
            state["res"] = res
            _show_layout(layout)
            _draw_bg()
            storage["train_walk"] = res
            storage["walk_layout"] = layout
            _draw_route(tuple(layout.start))
            status.text = ok("Trained. Click a free cell to set the start.")
        except ValueError as exc:
            status.text = error(str(exc))

    def set_start(row, col):
        """Set the start from a grid click; walls, goal and trap show a message."""
        layout = state["layout"]
        if layout is None:
            status.text = error("Train first, then click a cell.")
            return
        r, c = int(row), int(col)
        if not (0 <= r < layout.height and 0 <= c < layout.width):
            status.text = error("That cell is outside the grid.")
            return
        code = layout.cells[r][c]
        if code == grid.WALL:
            status.text = error("A wall cannot be the start. Click a free cell.")
            return
        if code == grid.GOAL:
            status.text = error("The goal cannot be the start. Click a free cell.")
            return
        if code == grid.TRAP:
            status.text = error("The trap cannot be the start. Click a free cell.")
            return
        _draw_route((r, c))
        status.text = ok("Start set. Press Walk to animate.")

    def _tick():
        route = state["route"]
        if route is None:
            return
        idx = state["idx"]
        if idx >= len(route["cells"]):
            stop_walk()
            return
        r, c = route["cells"][idx]
        agent_src.data = dict(x=[c], y=[r])
        state["idx"] = idx + 1

    def stop_walk():
        cb = state.get("cb")
        if cb is not None:
            try:
                from bokeh.io import curdoc
                curdoc().remove_periodic_callback(cb)
            except ValueError:
                pass
            state["cb"] = None

    def walk():
        route = state["route"]
        if state["res"] is None or route is None:
            status.text = error("Train first, then click a start cell.")
            return
        stop_walk()
        state["idx"] = 0
        from bokeh.io import curdoc
        state["cb"] = curdoc().add_periodic_callback(_tick, WALK_STEP_MS)
        status.text = ok(f"Walking: {route['outcome']} after {len(route['actions'])} moves.")

    def on_tap(event):
        set_start(event.y, event.x)

    def refresh():
        if state["layout"] is None:
            _show_layout(grid.preset(preset.value))

    p.on_event("tap", on_tap)
    train_btn.on_click(train)
    walk_btn.on_click(walk)
    preset.on_change("value", lambda attr, old, new: _show_layout(grid.preset(new)))
    refresh()
    panel = control_panel(
        ("Setup", [preset, step_cost]),
        ("Settings", [alpha, gamma, epsilon]),
        ("Run", [train_btn, walk_btn, status]),
    )
    return tab_layout(panel, [p, log_table],
                      intro="Click a free cell to set the start; its greedy path is drawn at once. "
                            "Press Walk to animate the agent until goal, trap or 50 moves."), \
        {"train": train, "walk": walk, "set_start": set_start, "refresh": refresh}
