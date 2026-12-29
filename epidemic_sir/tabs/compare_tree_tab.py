"""Compare and tree tab: pin a run, compare with a new one, trace who infected whom."""
import numpy as np
from bokeh.models import ColumnDataSource, Button
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, status_div, ok, error

TAB = {"title": "Compare and tree", "order": 4}


def _params():
    return {
        "r0": 2.5, "infectious_days": 5, "vaccination_pct": 0,
        "isolation_pct": 0, "isolation_delay_days": 0, "beds": 60,
        "town_type": "simple", "seed": 1,
    }


def compare_tree_tab_layout(engine, storage):
    pin_btn = Button(label="Pin this run", button_type="default")
    new_btn = Button(label="Run new", button_type="primary")
    clear_btn = Button(label="Clear pinned runs", button_type="default")
    status = status_div()
    storage.setdefault("compare", {"pinned": None, "new": None})

    pinned_src = ColumnDataSource(dict(day=[], infected=[]))
    new_src = ColumnDataSource(dict(day=[], infected=[]))
    cp = figure(title="Infected people: pinned run and new run", x_axis_label="day", y_axis_label="infected (people)", sizing_mode="stretch_width", height=420)
    cp.line("day", "infected", source=pinned_src, color="#1a73e8", line_dash="dashed", line_width=2, legend_label="pinned run")
    cp.line("day", "infected", source=new_src, color="#d93025", line_width=2, legend_label="new run")
    cp.legend.location = "top_right"

    tree = figure(title="Transmission tree: first cases and their infections", x_axis_label="generation", y_axis_label="infection day", sizing_mode="stretch_width", height=420)
    edge_src = ColumnDataSource(dict(x0=[], y0=[], x1=[], y1=[]))
    node_src = ColumnDataSource(dict(x=[], y=[]))
    tree.segment("x0", "y0", "x1", "y1", source=edge_src, color="#9aa0a6")
    tree.scatter("x", "y", source=node_src, size=6, color="#d93025")

    def show_pinned(tl):
        pinned_src.data = dict(day=tl["times"], infected=tl["counts"]["I"])

    def show_new(tl):
        new_src.data = dict(day=tl["times"], infected=tl["counts"]["I"])
        lay = engine.tree_layout(tl["person"])
        gen = lay["nodes"]["generation"]
        day = lay["nodes"]["day"]
        ids = lay["nodes"]["id"]
        pos = {int(i): (int(g), float(d)) for i, g, d in zip(ids, gen, day)}
        x0, y0, x1, y1 = [], [], [], []
        for a, b in lay["edges"]:
            if a in pos and b in pos:
                x0.append(pos[a][0]); y0.append(pos[a][1]); x1.append(pos[b][0]); y1.append(pos[b][1])
        edge_src.data = dict(x0=x0, y0=y0, x1=x1, y1=y1)
        node_src.data = dict(x=gen.astype(float), y=day.astype(float))

    def refresh():
        c = storage["compare"]
        if c.get("new") is None:
            # Draw a default run when the tab opens so the tree and curves are not empty.
            try:
                c["new"] = engine.run_outbreak(_params())
            except ValueError as exc:
                status.text = error(str(exc))
                return
            status.text = ok("Default run shown. Pin it, change measures in another tab, then run new to compare.")
        # The pinned curve persists: it is redrawn on every update until cleared.
        if c.get("pinned") is not None:
            show_pinned(c["pinned"])
        show_new(c["new"])

    def pin():
        c = storage["compare"]
        if c.get("new") is None:
            status.text = error("Run a new outbreak before pinning it.")
            return
        c["pinned"] = c["new"]
        show_pinned(c["pinned"])
        status.text = ok("Pinned. Change the measures in another tab and run again.")

    def run_new():
        try:
            tl = engine.run_outbreak(_params())
        except ValueError as exc:
            status.text = error(str(exc))
            return
        storage["compare"]["new"] = tl
        show_new(tl)
        if storage["compare"].get("pinned") is not None:
            show_pinned(storage["compare"]["pinned"])
        status.text = ok("New run done.")

    def clear():
        storage["compare"]["pinned"] = None
        pinned_src.data = dict(day=[], infected=[])
        status.text = ok("Pinned run cleared.")

    pin_btn.on_click(pin)
    new_btn.on_click(run_new)
    clear_btn.on_click(clear)
    refresh()
    panel = control_panel(("1 Compare", [pin_btn, new_btn, clear_btn, status]))
    return tab_layout(panel, [cp, tree], intro="Pin a run, change the measures in another tab, run new, and compare. The tree traces each infection back to its source."), {"run": run_new, "pin": pin, "clear": clear, "refresh": refresh}
