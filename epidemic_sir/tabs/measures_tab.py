"""Measures tab: vaccination, isolation and hospital beds."""
import numpy as np
from bokeh.models import ColumnDataSource, Slider, Button
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, status_div, ok, error, facts_table
from tabs._shared import empty_map_source, map_data

TAB = {"title": "Measures", "order": 2}


def measures_tab_layout(engine, storage):
    # Default 15%: with 20 beds the default run peaks at 25 severe cases (crosses the bed line) and 225 people are vaccinated (visible blue).
    vacc = Slider(title="Vaccination coverage (%)", start=0, end=100, value=15, step=1)
    iso = Slider(title="Share of infectious people isolated (%)", start=0, end=100, value=0, step=1)
    delay = Slider(title="Isolation delay (days after infection)", start=0, end=14, value=2, step=0.25)
    beds = Slider(title="Hospital beds (count)", start=0, end=300, value=20, step=1)
    run_btn = Button(label="Run with these measures", button_type="primary")
    status = status_div()
    storage.setdefault("measures", {})

    map_src = empty_map_source()
    sev_src = ColumnDataSource(dict(day=[], severe=[]))
    cap_src = ColumnDataSource(dict(day=[0, 30], beds=[20, 20]))
    counter = facts_table({"beds used": 0, "beds total": 20, "without bed": 0})

    mp = figure(title="Vaccinated (blue), susceptible, infected (red), recovered and dead", sizing_mode="stretch_width", height=520,
                x_range=(-0.02, 1.02), y_range=(-0.02, 1.02))
    mp.scatter("x", "y", source=map_src, size=6, color="colour", alpha=0.85, legend_field="label")
    mp.axis.visible = False
    mp.grid.visible = False
    # Legend lists every state with the colour its dots use, placed outside the dots.
    mp.legend.location = "top_left"
    mp.add_layout(mp.legend[0], "above")

    sp = figure(title="Severe cases against hospital beds", x_axis_label="day", y_axis_label="people needing a bed", sizing_mode="stretch_width", height=520)
    sp.line("day", "severe", source=sev_src, color="#d93025", line_width=2, legend_label="severe cases")
    sp.line("day", "beds", source=cap_src, color="#202124", line_dash="dashed", legend_label="hospital beds")
    sp.legend.location = "top_right"

    def show(timeline, frame):
        map_src.data = map_data(timeline, frame)
        sev_src.data = dict(day=timeline["times"], severe=timeline["counts"]["severe"])
        cap_src.data = dict(day=timeline["times"], beds=np.full(len(timeline["times"]), timeline["params"]["beds"]))
        pk = int(timeline["counts"]["severe"].max())
        b = timeline["params"]["beds"]
        unmet = max(0, pk - b)
        counter.source.data = {"item": ["beds used (people)", "beds total (beds)", "without bed (people)"],
                               "value": [int(min(pk, b)), b, unmet]}

    def params():
        return {
            "r0": 2.5, "infectious_days": 5, "vaccination_pct": vacc.value,
            "isolation_pct": iso.value, "isolation_delay_days": delay.value,
            "beds": beds.value, "town_type": "simple", "seed": 1,
        }

    def refresh():
        tl = storage["measures"].get("timeline")
        if tl is None:
            # Draw a default run when the tab opens instead of empty plots.
            try:
                tl = engine.run_outbreak(params())
            except ValueError as exc:
                status.text = error(str(exc))
                return
            storage["measures"]["timeline"] = tl
            show(tl, len(tl["snapshots"]) - 1)
            status.text = ok("Default run shown. Press Run to change the measures.")
            return
        show(tl, len(tl["snapshots"]) - 1)

    def run():
        try:
            tl = engine.run_outbreak(params())
        except ValueError as exc:
            status.text = error(str(exc))
            return
        storage["measures"]["timeline"] = tl
        show(tl, len(tl["snapshots"]) - 1)
        status.text = ok("Run done. Blue people cannot be infected.")

    run_btn.on_click(run)
    refresh()
    panel = control_panel(
        ("1 Vaccination", [vacc]),
        ("2 Isolation", [iso, delay]),
        ("3 Hospital", [beds]),
        ("4 Run", [run_btn, status]),
    )
    return tab_layout(panel, [mp, sp], counter, intro="Vaccinated people are blue and cannot be infected. Once the red curve crosses the dashed bed line, cases go without a bed."), {"run": run, "refresh": refresh}
