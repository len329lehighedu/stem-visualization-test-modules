"""Graph & weights tab: edit edge weights and see the path cost change."""

from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, LabelSet, TextInput
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, status_div, ok, error

TAB = {"title": "Graph & weights", "order": 2}

NODE_POS = {
    "A": (0, 1), "B": (1, 2), "C": (1, 0), "D": (2, 1),
    "E": (3, 2), "F": (4, 1), "G": (4, 3), "H": (5, 2),
}


def graph_tab_layout(engine, storage):
    """Build the graph tab; returns (layout, actions)."""
    from engine.session_state import State
    if "state" not in storage:
        storage["state"] = State()
    state = storage["state"]
    status = status_div()
    intro = Div(text="")
    edge_select = TextInput(title="Edge (u-v)", value="A-B", width=CONTROL_WIDTH)
    weight_input = TextInput(title="New weight (0 to 99)",
                             value=str(state.weights[("A", "B")]), width=CONTROL_WIDTH)
    apply_btn = Button(label="Apply weight", width=CONTROL_WIDTH)
    reset_btn = Button(label="Reset weights", width=CONTROL_WIDTH)
    table_div = Div(text="", width=CONTROL_WIDTH + 200)

    src = ColumnDataSource(data=dict(x=[], y=[], label=[], color=[]))
    edges_src = ColumnDataSource(data=dict(x0=[], y0=[], x1=[], y1=[], mid_x=[], mid_y=[], text=[]))
    path_src = ColumnDataSource(data=dict(x0=[], y0=[], x1=[], y1=[]))

    fig = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Edge weights and shortest path",
                 toolbar_location=None, x_range=(-0.5, 5.5), y_range=(-0.5, 3.5))
    fig.axis.visible = False
    fig.grid.visible = False
    fig.segment(x0="x0", y0="y0", x1="x1", y1="y1", source=edges_src, line_width=2, color="#9aa4b2")
    fig.segment(x0="x0", y0="y0", x1="x1", y1="y1", source=path_src, line_width=6, color="#c62828")
    fig.circle(x="x", y="y", size=36, source=src, color="color", line_color="#333")
    fig.add_layout(LabelSet(x="x", y="y", text="label", source=src, text_align="center", text_baseline="middle"))
    # Weight labels sit beside the edge midpoint on a white box so they stay readable over the red path.
    fig.add_layout(LabelSet(x="mid_x", y="mid_y", text="text", source=edges_src,
                            text_align="center", text_baseline="middle", text_color="#333",
                            background_fill_color="white", background_fill_alpha=1.0,
                            x_offset=0, y_offset=10))

    def _positions():
        return {n: NODE_POS.get(n, (i, 1)) for i, n in enumerate(state.graph.nodes)}

    def refresh():
        """Redraw the weighted graph and the table of current weights."""
        pos = _positions()
        nodes = list(state.graph.nodes)
        src.data = dict(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
            label=nodes,
            color=["#c62828" if n == state.start else "#d0d4da" for n in nodes],
        )
        eds = list(state.weights.items())
        edges_src.data = dict(
            x0=[pos[a][0] for (a, b), _ in eds], y0=[pos[a][1] for (a, b), _ in eds],
            x1=[pos[b][0] for (a, b), _ in eds], y1=[pos[b][1] for (a, b), _ in eds],
            mid_x=[(pos[a][0] + pos[b][0]) / 2 for (a, b), _ in eds],
            mid_y=[(pos[a][1] + pos[b][1]) / 2 + 0.12 for (a, b), _ in eds],
            text=[str(w) for _, w in eds],
        )
        path, cost = state.path()
        if path:
            pairs = list(zip(path[:-1], path[1:]))
            path_src.data = dict(
                x0=[pos[a][0] for a, _ in pairs], y0=[pos[a][1] for a, _ in pairs],
                x1=[pos[b][0] for _, b in pairs], y1=[pos[b][1] for _, b in pairs],
            )
            summary = f"Shortest path {state.start} to {state.end}: {' → '.join(path)}, total cost {cost}."
        else:
            path_src.data = dict(x0=[], y0=[], x1=[], y1=[])
            summary = f"{state.end} is unreachable from {state.start}."
        rows = "<br>".join(f"{a}-{b}: {w}" for (a, b), w in state.weights.items())
        table_div.text = f"<b>Edge weights (undirected)</b><br>{rows}<br><br>{summary}"
        intro.text = ("Edit edge weights as integers from 0 to 99. Each change restarts "
                      "the run from step one.")

    def apply_weight():
        """Read the edge and weight text, validate and apply it."""
        text = (edge_select.value or "").replace(" ", "")
        if "-" not in text:
            status.text = error("Enter an edge as two node labels, for example A-B.")
            return
        u, v = text.split("-", 1)
        try:
            state.set_weight(u, v, weight_input.value)
            status.text = ok(f"Weight of {u}-{v} set to {state.weights[tuple(sorted((u, v)))]}; run restarted.")
        except ValueError as exc:
            status.text = error(str(exc))
        refresh()

    def reset_weights():
        state.reset_weights()
        weight_input.value = str(state.weights[("A", "B")])
        status.text = ok("Built-in weights restored; run restarted.")
        refresh()

    apply_btn.on_click(apply_weight)
    reset_btn.on_click(reset_weights)

    controls = column(intro, edge_select, weight_input, apply_btn, reset_btn, status,
                      width=CONTROL_WIDTH + 20)
    layout = row(controls, column(fig, table_div, sizing_mode="stretch_width"),
                 sizing_mode="stretch_width")
    refresh()
    actions = {"apply_weight": apply_weight, "reset_weights": reset_weights,
               "refresh": refresh}
    return layout, actions
