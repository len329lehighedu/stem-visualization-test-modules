"""Walkthrough tab: step through Dijkstra with predict mode and plots."""

from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Select, Toggle, LabelSet
from bokeh.plotting import figure

from engine import graphs
from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error

TAB = {"title": "Walkthrough", "order": 1}

NODE_POS = {
    "A": (0, 1), "B": (1, 2), "C": (1, 0), "D": (2, 1),
    "E": (3, 2), "F": (4, 1), "G": (4, 3), "H": (5, 2),
}


def _state_for(storage):
    """Return the State stored for this session, creating it on first use."""
    from engine.session_state import State
    if "state" not in storage:
        storage["state"] = State()
    return storage["state"]


def walkthrough_tab_layout(engine, storage):
    """Build the walkthrough tab; returns (layout, actions)."""
    state = _state_for(storage)
    nodes = list(state.graph.nodes)
    status = status_div()
    step_label = Div(text="")
    explain = Div(text="", width=CONTROL_WIDTH)

    graph_select = Select(title="Graph", value=state.graph_name,
                          options=list(graphs.GRAPHS), width=CONTROL_WIDTH)
    start_select = Select(title="Start node", value=state.start,
                          options=nodes, width=CONTROL_WIDTH)
    end_select = Select(title="End node", value=state.end,
                        options=nodes, width=CONTROL_WIDTH)
    predict = Toggle(label="Predict the next node", active=state.predict_mode,
                     width=CONTROL_WIDTH)
    prev_btn = Button(label="Previous step", width=CONTROL_WIDTH)
    next_btn = Button(label="Next step", width=CONTROL_WIDTH)
    restart_btn = Button(label="Start again", width=CONTROL_WIDTH)
    prompt = Div(text="", width=CONTROL_WIDTH)

    graph_src = ColumnDataSource(data=dict(x=[], y=[], label=[], state=[], color=[]))
    edge_src = ColumnDataSource(data=dict(x0=[], y0=[], x1=[], y1=[], kind=[]))
    queue_src = ColumnDataSource(data=dict(node=[], dist=[], label=[]))
    path_src = ColumnDataSource(data=dict(step=[], node=[], cost=[]))

    graph_fig = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                       title="Graph states", toolbar_location=None,
                       x_range=(-0.5, 5.5), y_range=(-0.5, 3.5))
    graph_fig.axis.visible = False
    graph_fig.grid.visible = False
    graph_fig.segment(x0="x0", y0="y0", x1="x1", y1="y1", source=edge_src,
                      line_width=2, color="#9aa4b2")
    graph_fig.circle(x="x", y="y", size=38, source=graph_src, color="color",
                     line_color="#333")
    graph_fig.add_layout(LabelSet(x="x", y="y", text="label", source=graph_src,
                                  text_align="center", text_baseline="middle"))

    queue_fig = figure(height=DIAGNOSTIC_HEIGHT, width=420, title="Queue and distances",
                       toolbar_location=None, x_range=["-"], tools="")
    queue_fig.y_range.start = 0
    queue_fig.y_range.end = 1
    queue_fig.yaxis.axis_label = "tentative distance (cost units)"
    queue_fig.xaxis.axis_label = "queued node"
    queue_fig.vbar(x="node", top="dist", width=0.6, source=queue_src, color="#4a90d9")
    queue_fig.add_layout(LabelSet(x="node", y="dist", text="label", source=queue_src,
                                  text_align="center", text_baseline="bottom"))
    relax_div = Div(text="", width=420)
    path_div = Div(text="", width=420)

    def _positions():
        return {n: NODE_POS.get(n, (i, 1)) for i, n in enumerate(state.graph.nodes)}

    def _fmt(value):
        return "∞" if value is None else str(value)

    def refresh():
        """Redraw the whole tab from the current state."""
        snap = state.current()
        pos = _positions()
        step_label.text = f"<b>Step {state.index} of {len(state.snapshots)}</b>"
        final_path, cost = state.path()
        on_path = set(final_path) if final_path else set()
        explain.text = snap.explanation
        xs, ys, labels, states, colors = [], [], [], [], []
        for n in state.graph.nodes:
            x, y = pos[n]
            if n in snap.finished:
                st, col = "finished", "#2e7d32"
            elif any(q[1] == n for q in snap.queue):
                st, col = "in queue", "#f2a900"
            else:
                st, col = "unseen", "#d0d4da"
            if n in on_path and state.index == len(state.snapshots):
                col = "#c62828"
            xs.append(x); ys.append(y); labels.append(n); states.append(st); colors.append(col)
        graph_src.data = dict(x=xs, y=ys, label=labels, state=states, color=colors)
        ex0, ey0, ex1, ey1, kinds = [], [], [], [], []
        for (a, b), w in state.weights.items():
            ex0.append(pos[a][0]); ey0.append(pos[a][1])
            ex1.append(pos[b][0]); ey1.append(pos[b][1])
            kinds.append("edge")
        edge_src.data = dict(x0=ex0, y0=ey0, x1=ex1, y1=ey1, kind=kinds)

        # Queue plot: every queued node at its tentative distance, from step one.
        # Infinite distances are drawn as a zero-height bar labelled "∞".
        qn = [q[1] for q in snap.queue]
        qd = [0 if q[0] is None else q[0] for q in snap.queue]
        ql = [_fmt(q[0]) for q in snap.queue]
        queue_src.data = dict(node=qn, dist=qd, label=ql)
        queue_fig.x_range.factors = qn if qn else ["-"]
        finite = [q[0] for q in snap.queue if q[0] is not None]
        top = max(finite) if finite else 1
        queue_fig.y_range.end = top * 1.25 + 1

        relax_div.text = ("<b>Relaxed edges</b><br>" + "<br>".join(
            f"{u}–{v}: old {_fmt(o)}, new {_fmt(n)} ({'improved' if c else 'kept'})"
            for u, v, o, n, c in snap.relaxed) if snap.relaxed else "No edge relaxed at this step.")
        if final_path:
            path_rows = []
            prev = None
            for i, node in enumerate(final_path):
                path_rows.append((i + 1, node, state.final().dist[node]))
                prev = node
            path_src.data = dict(step=[r[0] for r in path_rows],
                                 node=[r[1] for r in path_rows],
                                 cost=[r[2] for r in path_rows])
            path_div.text = (f"<b>Shortest path {state.start} to {state.end}</b>: "
                             f"{' → '.join(final_path)}, total cost {cost}")
        else:
            path_src.data = dict(step=[], node=[], cost=[])
            path_div.text = (f"<b>{state.end} is unreachable from {state.start}.</b>")
        if state.predict_mode and state.index < len(state.snapshots):
            prompt.text = ("<b>Predict:</b> click the node you expect to be picked next "
                           "(the smallest tentative distance in the queue).")
        else:
            prompt.text = ""

    def _message(text, good):
        status.text = ok(text) if good else error(text)

    def on_next():
        state.step(+1)
        refresh()

    def on_prev():
        state.step(-1)
        refresh()

    def on_restart():
        state.step(0)
        refresh()

    def on_graph(attr, old, new):
        state.set_graph(new)
        start_select.options = list(state.graph.nodes)
        start_select.value = state.start
        end_select.options = list(state.graph.nodes)
        end_select.value = state.end
        refresh()

    def on_start(attr, old, new):
        try:
            state.set_start(new)
            _message(f"Run restarted from {new}.", True)
        except ValueError as exc:
            start_select.value = old
            _message(str(exc), False)
        refresh()

    def on_end(attr, old, new):
        try:
            state.set_end(new)
            _message(f"Path highlighted to {new}.", True)
        except ValueError as exc:
            end_select.value = old
            _message(str(exc), False)
        refresh()

    def on_predict(attr, old, new):
        state.predict_mode = bool(new)
        refresh()

    def on_graph_click(event):
        """Predict-mode check on a click at the nearest node."""
        if not state.predict_mode or state.index >= len(state.snapshots):
            return
        from engine import dijkstra as dj
        x, y = event.x, event.y
        best, best_d = None, 1e9
        for n, (px, py) in _positions().items():
            dd = (px - x) ** 2 + (py - y) ** 2
            if dd < best_d:
                best, best_d = n, dd
        if best is None or best_d > 0.25:
            return
        snap = state.current()
        if dj.predict_ok(snap, best):
            state.step(+1)
            _message(f"Correct: {best} was the smallest tentative distance.", True)
        else:
            _message(f"Not {best}: pick the node with the smallest total distance in the queue, "
                     "not simply the nearest neighbour.", False)
        refresh()

    graph_select.on_change("value", on_graph)
    start_select.on_change("value", on_start)
    end_select.on_change("value", on_end)
    predict.on_change("active", on_predict)
    prev_btn.on_click(on_prev)
    next_btn.on_click(on_next)
    restart_btn.on_click(on_restart)
    graph_fig.on_event("tap", on_graph_click)

    controls = column(graph_select, start_select, end_select, predict,
                      prev_btn, next_btn, restart_btn, prompt, status,
                      width=CONTROL_WIDTH + 20)
    main = column(graph_fig, section_label("Step explanation"), step_label, explain,
                  sizing_mode="stretch_width")
    diagnostics = row(queue_fig, column(relax_div, path_div, width=440),
                      sizing_mode="stretch_width")
    layout = row(controls, column(main, diagnostics, sizing_mode="stretch_width"),
                 sizing_mode="stretch_width")

    actions = {"next": on_next, "prev": on_prev, "restart": on_restart,
               "refresh": refresh}
    refresh()
    return layout, actions
