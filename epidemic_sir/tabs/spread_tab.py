"""Spread tab: watch the outbreak on the map, with the curves beside it."""
from bokeh.models import ColumnDataSource, Select, Slider, Button
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, status_div, ok, error, facts_table, COLORS
from tabs._shared import STATE_COLOURS, empty_map_source, map_data, curve_data

TAB = {"title": "Spread", "order": 1}


def spread_tab_layout(engine, storage):
    r0 = Slider(title="Basic reproduction number R0 (no unit)", start=0.5, end=6, value=2.5, step=0.1)
    infectious = Slider(title="Infectious period (days)", start=1, end=21, value=5, step=1)
    town = Select(title="Town type", value="simple", options=["simple", "structured"])
    run_btn = Button(label="Run outbreak", button_type="primary")
    status = status_div()

    map_src = empty_map_source()
    curve_src = ColumnDataSource(dict(day=[], susceptible=[], infected=[], recovered=[]))
    stats = facts_table({"peak infected (people)": "not run yet"})

    mp = figure(title="The town: one dot per person", sizing_mode="stretch_width", height=520,
                x_range=(-0.02, 1.02), y_range=(-0.02, 1.02), tools="hover")
    mp.scatter("x", "y", source=map_src, size=6, color="colour", alpha=0.85, legend_field="label")
    mp.axis.visible = False
    mp.grid.visible = False
    # Legend outside the map area so no dots are covered.
    mp.legend.location = "top_left"
    mp.add_layout(mp.legend[0], "above")

    cp = figure(title="Counts over time", x_axis_label="day", y_axis_label="people", sizing_mode="stretch_width", height=520)
    cp.line("day", "susceptible", source=curve_src, color=STATE_COLOURS["S"], legend_label="susceptible")
    cp.line("day", "infected", source=curve_src, color=STATE_COLOURS["I"], legend_label="infected", line_width=2)
    cp.line("day", "recovered", source=curve_src, color=STATE_COLOURS["R"], legend_label="recovered")
    cp.legend.location = "top_right"

    storage.setdefault("spread", {})

    def params():
        return {
            "r0": r0.value, "infectious_days": infectious.value, "vaccination_pct": 0,
            "isolation_pct": 0, "isolation_delay_days": 0, "beds": 60,
            "town_type": town.value, "seed": 1,
        }

    def show(timeline, frame):
        map_src.data = map_data(timeline, frame)
        curve_src.data = curve_data(timeline)
        stats.source.data = {"item": ["peak infected (people)"], "value": [int(timeline["counts"]["I"].max())]}

    def refresh():
        tl = storage["spread"].get("timeline")
        if tl is None:
            # Draw a default run when the tab opens, so the learner never sees empty plots.
            try:
                tl = engine.run_outbreak(params())
            except ValueError as exc:
                status.text = error(str(exc))
                return
            storage["spread"]["timeline"] = tl
            show(tl, len(tl["snapshots"]) - 1)
            status.text = ok("Default run shown. Press Run outbreak to change the disease or town.")
            return
        show(tl, len(tl["snapshots"]) - 1)

    def run():
        try:
            tl = engine.run_outbreak(params())
        except ValueError as exc:
            status.text = error(str(exc))
            return
        storage["spread"]["timeline"] = tl
        show(tl, len(tl["snapshots"]) - 1)
        status.text = ok(f"Run done. Seed {tl['seed']} recorded; map and curves share the same moment.")

    run_btn.on_click(run)
    refresh()
    panel = control_panel(
        ("1 Disease", [r0, infectious]),
        ("2 Town", [town]),
        ("3 Run", [run_btn, status]),
    )
    main = [mp, cp]
    return tab_layout(panel, main, stats, intro="Each dot is a person. Press Run to see the outbreak; the graph beside the map shows the same moment."), {"run": run, "refresh": refresh}
