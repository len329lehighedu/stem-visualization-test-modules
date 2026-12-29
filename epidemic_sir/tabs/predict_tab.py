"""Predict tab: record a guess, run, then reveal whether it was right."""
from bokeh.models import ColumnDataSource, Select, Slider, Button
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, status_div, ok, error, facts_table
from tabs._shared import empty_map_source, map_data

TAB = {"title": "Predict", "order": 5}


def predict_tab_layout(engine, storage):
    guess = Select(title="My prediction", value="stops the outbreak",
                   options=["stops the outbreak", "does not stop the outbreak"])
    vacc = Slider(title="Vaccination coverage (%)", start=0, end=100, value=70, step=1)
    r0 = Slider(title="Basic reproduction number R0 (no unit)", start=0.5, end=6, value=2.5, step=0.1)
    run_btn = Button(label="Run and reveal", button_type="primary")
    status = status_div()
    storage.setdefault("predict", {"prediction": None, "timeline": None})

    map_src = empty_map_source()
    curve_src = ColumnDataSource(dict(day=[], infected=[], recovered=[]))
    result = facts_table({"outcome (text)": "not revealed", "total infected (people)": "not revealed"})

    mp = figure(title="After the run", sizing_mode="stretch_width", height=520, x_range=(-0.02, 1.02), y_range=(-0.02, 1.02))
    mp.scatter("x", "y", source=map_src, size=6, color="colour", alpha=0.85, legend_field="label")
    mp.axis.visible = False
    mp.grid.visible = False
    mp.legend.location = "top_left"
    mp.add_layout(mp.legend[0], "above")

    cp = figure(title="Infected and recovered over time", x_axis_label="day", y_axis_label="people", sizing_mode="stretch_width", height=520)
    cp.line("day", "infected", source=curve_src, color="#d93025", line_width=2, legend_label="infected")
    cp.line("day", "recovered", source=curve_src, color="#188038", legend_label="recovered")
    cp.legend.location = "top_right"

    def show(tl):
        map_src.data = map_data(tl, len(tl["snapshots"]) - 1)
        curve_src.data = dict(day=tl["times"], infected=tl["counts"]["I"], recovered=tl["counts"]["R"])

    def refresh():
        tl = storage["predict"].get("timeline")
        if tl is None:
            # Draw a default run when the tab opens instead of empty plots.
            try:
                tl = engine.run_outbreak({
                    "r0": r0.value, "infectious_days": 5, "vaccination_pct": vacc.value,
                    "isolation_pct": 0, "isolation_delay_days": 0, "beds": 60,
                    "town_type": "simple", "seed": 1,
                })
            except ValueError as exc:
                status.text = error(str(exc))
                return
            storage["predict"]["timeline"] = tl
            show(tl)
            status.text = ok("Default run shown. Make a guess, then press Run and reveal.")
            return
        show(tl)

    def run():
        # The prediction is stored before the run, as the challenge requires.
        try:
            pred = engine.record_prediction(guess.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        storage["predict"]["prediction"] = pred
        try:
            tl = engine.run_outbreak({
                "r0": r0.value, "infectious_days": 5, "vaccination_pct": vacc.value,
                "isolation_pct": 0, "isolation_delay_days": 0, "beds": 60,
                "town_type": "simple", "seed": 1,
            })
        except ValueError as exc:
            status.text = error(str(exc))
            return
        storage["predict"]["timeline"] = tl
        show(tl)
        rev = engine.reveal(pred, tl)
        result.source.data = {"item": ["outcome (text)", "total infected (people)"],
                              "value": [rev["outcome"], rev["total_infected"]]}
        if rev["correct"]:
            status.text = ok(f"Your prediction was correct: the outbreak {rev['outcome']}.")
        else:
            status.text = error(f"Not this time: the outbreak {rev['outcome']}.")

    run_btn.on_click(run)
    refresh()
    panel = control_panel(
        ("1 Predict", [guess]),
        ("2 Settings", [vacc, r0]),
        ("3 Run", [run_btn, status]),
    )
    return tab_layout(panel, [mp, cp], result, intro="Guess first, then run. Your guess is recorded before the outbreak is simulated."), {"run": run, "refresh": refresh}
