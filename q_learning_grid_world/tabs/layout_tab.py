"""Layout tab: edit goal, trap and walls, then retrain."""
from bokeh.models import ColumnDataSource, Select, Slider, Button, LabelSet
from bokeh.plotting import figure

from engine import check_input, grid, policy
from module_theme import control_panel, error, ok, status_div, tab_layout

TAB = {"order": 40, "title": "Layout"}


def layout_tab_layout(engine, storage):
    """Build the Layout tab. Returns (layout, actions)."""
    preset = Select(title="Start from preset", value="corridor_trap",
                    options=list(grid.PRESET_NAMES))
    edit_mode = Select(title="Edit on click: goal, trap or wall", value="goal",
                       options=["goal", "trap", "wall"])
    step_cost = Slider(title="Step cost (reward per move)", start=0.0, end=0.1,
                       value=0.04, step=0.01)
    alpha = Slider(title="Learning rate alpha", start=0.05, end=1.0, value=0.5, step=0.05)
    gamma = Slider(title="Discount gamma", start=0.0, end=0.99, value=0.95, step=0.01)
    epsilon = Slider(title="Exploration epsilon", start=0.0, end=1.0, value=0.2, step=0.05)
    retrain_btn = Button(label="Retrain", button_type="primary")
    status = status_div()

    src = ColumnDataSource(dict(x=[], y=[], value=[], label=[]))
    arrows = ColumnDataSource(dict(x0=[], y0=[], x1=[], y1=[]))
    walls = ColumnDataSource(dict(x=[], y=[]))
    special = ColumnDataSource(dict(x=[], y=[], color=[]))

    p = figure(title="Edited layout: max Q and best move", sizing_mode="stretch_width", height=460,
               x_axis_label="column", y_axis_label="row")
    p.y_range.flipped = True
    p.rect(x="x", y="y", width=1, height=1, source=src, fill_color="#ffffff",
           line_color="#999999")
    p.scatter(x="x", y="y", size=6, source=walls, color="#888888", marker="square")
    p.scatter(x="x", y="y", size=18, source=special, color="color", marker="circle")
    p.segment(x0="x0", y0="y0", x1="x1", y1="y1", source=arrows, line_color="#1f4e79",
              line_width=2)
    p.add_layout(LabelSet(x="x", y="y", text="label", source=src, text_align="center",
                          text_baseline="middle", y_offset=-14, text_font_size="11px"))

    state = {"layout": None}

    def _show(layout):
        state["layout"] = layout
        special.data = dict(
            x=[layout.goal[1], layout.trap[1]],
            y=[layout.goal[0], layout.trap[0]],
            color=["#2ca02c", "#d62728"])
        walls.data = dict(
            x=[c for r in range(layout.height) for c in range(layout.width)
               if layout.cells[r][c] == grid.WALL],
            y=[r for r in range(layout.height) for c in range(layout.width)
               if layout.cells[r][c] == grid.WALL])

    def _draw_q(res, layout):
        max_q, argmax = policy.best_move_grid(res.Q, layout)
        rows, cols, vals, labels, ax, ay, ex, ey = [], [], [], [], [], [], [], []
        d = {0: (0, -0.35), 1: (0, 0.35), 2: (-0.35, 0), 3: (0.35, 0)}
        for r in range(layout.height):
            for c in range(layout.width):
                if max_q[r, c] != max_q[r, c]:
                    continue
                rows.append(r)
                cols.append(c)
                vals.append(float(max_q[r, c]))
                labels.append(f"{max_q[r, c]:.2f}")
                dx, dy = d[int(argmax[r, c])]
                ax.append(c)
                ay.append(r)
                ex.append(c + dx)
                ey.append(r + dy)
        src.data = dict(x=cols, y=rows, value=vals, label=labels)
        arrows.data = dict(x0=ax, y0=ay, x1=ex, y1=ey)

    def apply_click(row, col):
        """Apply the chosen edit to a clicked cell; a bad edit keeps the old grid."""
        layout = state["layout"] or grid.preset(preset.value)
        try:
            new = grid.apply_edit(layout, edit_mode.value, int(row), int(col))
        except ValueError as exc:
            status.text = error(str(exc))
            return
        _show(new)
        status.text = ok("Edit applied. Press Retrain to learn on this layout.")

    def retrain():
        try:
            check_input.validate_settings(alpha.value, gamma.value, epsilon.value,
                                          step_cost.value, 500)
            layout = state["layout"] or grid.preset(preset.value)
            grid.validate_layout(layout)
            res = engine.train(layout, dict(alpha=alpha.value, gamma=gamma.value,
                                            epsilon=epsilon.value, step_cost=step_cost.value,
                                            n_episodes=500), seed=0)
            storage["layout"] = layout
            storage["layout_result"] = res
            _draw_q(res, layout)
            status.text = ok("Retrained on the edited layout.")
        except ValueError as exc:
            status.text = error(str(exc))

    def refresh():
        if state["layout"] is None or state["layout"].name != preset.value:
            _show(grid.preset(preset.value))
            storage.pop("layout_result", None)
            src.data = dict(x=[], y=[], value=[], label=[])
            arrows.data = dict(x0=[], y0=[], x1=[], y1=[])

    def on_preset(attr, old, new):
        _show(grid.preset(new))
        src.data = dict(x=[], y=[], value=[], label=[])
        arrows.data = dict(x0=[], y0=[], x1=[], y1=[])
        status.text = ok("Preset loaded. Press Retrain to learn.")

    def on_tap(event):
        apply_click(event.y, event.x)

    p.on_event("tap", on_tap)
    preset.on_change("value", on_preset)
    retrain_btn.on_click(retrain)
    refresh()
    panel = control_panel(
        ("Grid", [preset, edit_mode]),
        ("Settings", [step_cost, alpha, gamma, epsilon]),
        ("Run", [retrain_btn, status]),
    )
    return tab_layout(panel, [p],
                      intro="Click a cell to apply the chosen edit. Invalid edits show an error "
                            "and keep the old grid. Press Retrain to learn on the edited layout."), \
        {"retrain": retrain, "refresh": refresh}
