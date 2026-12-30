"""Single update tab: take one epsilon-greedy move and show the update numbers."""
import numpy as np
from bokeh.models import ColumnDataSource, Select, Slider, Button, LabelSet
from bokeh.plotting import figure

from engine import check_input, grid, policy, qlearn
from module_theme import (control_panel, error, ok, status_div,
                          tab_layout)

TAB = {"order": 30, "title": "Single update"}


def single_update_tab_layout(engine, storage):
    """Build the Single update tab. Returns (layout, actions)."""
    preset = Select(title="Grid layout", value="corridor_trap",
                    options=list(grid.PRESET_NAMES))
    step_cost = Slider(title="Step cost (reward per move)", start=0.0, end=0.1,
                       value=0.04, step=0.01)
    alpha = Slider(title="Learning rate alpha", start=0.05, end=1.0, value=0.5, step=0.05)
    gamma = Slider(title="Discount gamma", start=0.0, end=0.99, value=0.95, step=0.01)
    epsilon = Slider(title="Exploration epsilon", start=0.0, end=1.0, value=0.2, step=0.05)
    step_btn = Button(label="Take one step", button_type="primary")
    reset_btn = Button(label="Reset table")
    status = status_div()

    grid_src = ColumnDataSource(dict(x=[], y=[], value=[], label=[]))
    cursor_src = ColumnDataSource(dict(x=[], y=[]))
    move_src = ColumnDataSource(dict(x0=[], y0=[], x1=[], y1=[]))
    new_src = ColumnDataSource(dict(x=[], y=[], label=[]))
    wall_src = ColumnDataSource(dict(x=[], y=[]))
    special = ColumnDataSource(dict(x=[], y=[], color=[]))
    p = figure(title="Max Q per cell; red outline is the current cell, blue line the move",
               sizing_mode="stretch_width", height=440,
               x_axis_label="column", y_axis_label="row")
    p.y_range.flipped = True
    p.rect(x="x", y="y", width=1, height=1, source=grid_src, fill_color="#ffffff",
           line_color="#999999")
    p.scatter(x="x", y="y", size=6, source=wall_src, color="#888888", marker="square",
              legend_label="wall")
    p.scatter(x="x", y="y", size=18, source=special, color="color", marker="circle")
    p.square(x="x", y="y", size=40, source=cursor_src, fill_alpha=0,
             line_color="#d62728", line_width=3)
    p.segment(x0="x0", y0="y0", x1="x1", y1="y1", source=move_src, line_color="#1f4e79",
              line_width=3)
    p.add_layout(LabelSet(x="x", y="y", text="label", source=grid_src, text_align="center",
                          text_baseline="middle", y_offset=-14, text_font_size="11px"))
    p.add_layout(LabelSet(x="x", y="y", text="label", source=new_src, text_align="center",
                          text_baseline="middle", y_offset=-14, text_font_size="11px",
                          text_color="#c2185b", text_font_style="bold"))

    table = ColumnDataSource(dict(field=[], value=[]))
    from bokeh.models import DataTable, TableColumn
    cols = [TableColumn(field="field", title="Quantity"), TableColumn(field="value", title="Value")]
    table_widget = DataTable(source=table, columns=cols, width=520, height=260)

    state = {"layout": None, "q": None, "cell": None, "clicks": 0}

    def _settings():
        return dict(alpha=alpha.value, gamma=gamma.value, epsilon=epsilon.value,
                    step_cost=step_cost.value, n_episodes=500)

    def _draw_grid():
        layout, q = state["layout"], state["q"]
        max_q, _ = policy.best_move_grid(q, layout)
        rows, cols, vals, labels = [], [], [], []
        for r in range(layout.height):
            for c in range(layout.width):
                if max_q[r, c] == max_q[r, c]:
                    rows.append(r)
                    cols.append(c)
                    vals.append(float(max_q[r, c]))
                    labels.append(f"{max_q[r, c]:.2f}")
        grid_src.data = dict(x=cols, y=rows, value=vals, label=labels)
        wall_src.data = dict(
            x=[c for r in range(layout.height) for c in range(layout.width)
               if layout.cells[r][c] == grid.WALL],
            y=[r for r in range(layout.height) for c in range(layout.width)
               if layout.cells[r][c] == grid.WALL])
        special.data = dict(x=[layout.goal[1], layout.trap[1]],
                            y=[layout.goal[0], layout.trap[0]],
                            color=["#2ca02c", "#d62728"])
        cell = state["cell"]
        cursor_src.data = dict(x=[cell[1]], y=[cell[0]]) if cell else dict(x=[], y=[])

    def _reset_table():
        layout = grid.preset(preset.value)
        state["layout"] = layout
        state["q"] = qlearn.initial_q(layout)
        state["cell"] = tuple(layout.start)
        table.data = dict(field=[], value=[])
        move_src.data = dict(x0=[], y0=[], x1=[], y1=[])
        new_src.data = dict(x=[], y=[], label=[])
        _draw_grid()

    def step():
        try:
            check_input.validate_settings(alpha.value, gamma.value, epsilon.value,
                                          step_cost.value, 500)
            if state["layout"] is None or state["layout"].name != preset.value:
                _reset_table()
            layout = state["layout"]
            cell = state["cell"]
            if layout.cells[cell[0]][cell[1]] in (grid.GOAL, grid.TRAP):
                cell = tuple(layout.start)
            # A new generator per click, seeded by the click count: clicks differ, a replay is the same.
            rng = np.random.default_rng(state["clicks"])
            state["clicks"] += 1
            if rng.random() < epsilon.value:
                action = int(rng.integers(4))
            else:
                action = int(np.argmax(state["q"][cell[0], cell[1]]))
            res = qlearn.single_step(state["q"], layout, cell, action, _settings())
            state["q"] = res["q"]
            state["cell"] = res["s_next"]
            move_src.data = dict(x0=[cell[1]], y0=[cell[0]],
                                 x1=[res["s_next"][1]], y1=[res["s_next"][0]])
            new_src.data = dict(x=[cell[1]], y=[cell[0]], label=[f"{res['q_new']:.2f}"])
            arrow_names = ["up", "down", "left", "right"]
            table.data = dict(
                field=["s (row, col)", "a (move)", "r (reward)", "s' (row, col)",
                       "Q old", "max Q next", "target", "error", "Q new"],
                value=[f"({cell[0]}, {cell[1]})", arrow_names[action], f"{res['r']:.3f}",
                       f"({res['s_next'][0]}, {res['s_next'][1]})", f"{res['q_old']:.3f}",
                       f"{res['max_next']:.3f}", f"{res['target']:.3f}",
                       f"{res['error']:.3f}", f"{res['q_new']:.3f}"])
            stored = float(state["q"][cell[0], cell[1], action])
            if abs(stored - res["q_new"]) > 1e-9:
                status.text = error("Stored table entry does not match the update.")
                return
            _draw_grid()
            status.text = ok("One update applied. The new value equals the stored table entry.")
        except ValueError as exc:
            status.text = error(str(exc))

    def reset():
        _reset_table()
        status.text = ok("Table reset to -1 everywhere.")

    def refresh():
        if state["layout"] is None:
            _reset_table()

    def on_setting(attr, old, new):
        _reset_table()

    preset.on_change("value", on_setting)
    step_btn.on_click(step)
    reset_btn.on_click(reset)
    refresh()
    panel = control_panel(
        ("Setup", [preset, step_cost]),
        ("Settings", [alpha, gamma, epsilon]),
        ("Step", [step_btn, reset_btn, status]),
    )
    return tab_layout(panel, [p, table_widget],
                      intro="Take one move at a time. Each click picks a move by epsilon-greedy "
                            "from the current cell and applies one Q-update."), \
        {"step": step, "reset": reset, "refresh": refresh}
