"""Hospital tab: bed line over the infected curve, overflow shading and deaths."""
from bokeh.models import ColumnDataSource, Button, Slider, TextInput, Band
from bokeh.plotting import figure
from bokeh.layouts import column

from module_theme import control_panel, tab_layout, status_div, ok, error
from engine.settings import OutbreakSettings
from engine.simulate import run_outbreak
from engine.validate import validate_beds, validate_seed

TAB = {"order": 30, "id": "hospital", "title": "Hospital capacity"}


def hospital_tab_layout(engine, storage):
    """Build the Hospital tab. Returns (layout, actions)."""
    run_btn = Button(label="Run", button_type="primary")
    new_seed_btn = Button(label="New seed")
    seed_in = TextInput(title="Random seed", value="1")
    beds = Slider(title="Hospital beds (whole number, 1 to 100)", start=1, end=100, value=15, step=1)
    coverage = Slider(title="Vaccination coverage (% of town)", start=0, end=95, value=0, step=5)
    delay = Slider(title="Isolation delay (days after infectious)", start=0, end=14, value=14, step=1)
    status = status_div()

    state_store = {"result": None}
    curve_src = ColumnDataSource(dict(day=[], infected=[], severe=[], beds=[]))
    overflow_src = ColumnDataSource(dict(day=[], lower=[], upper=[]))
    deaths_src = ColumnDataSource(dict(scenario=["Current run"], deaths=[0]))

    p = figure(title="Infected and severe cases against the bed line", sizing_mode="stretch_width", height=420,
               x_axis_label="day", y_axis_label="number of people")
    p.line("day", "infected", color="#d9473c", legend_label="Infected", source=curve_src, line_width=2)
    p.line("day", "severe", color="#8e44ad", legend_label="Severe cases needing beds", source=curve_src, line_width=2)
    p.line("day", "beds", color="#222222", line_dash="dashed", legend_label="Hospital beds", source=curve_src, line_width=2)
    p.add_layout(Band(base="day", lower="lower", upper="upper", source=overflow_src,
                      fill_color="#f2c94c", fill_alpha=0.35))
    p.legend.location = "top_right"

    p_deaths = figure(title="Deaths in this run", width=320, height=420, x_range=["Current run"],
                      y_axis_label="deaths")
    p_deaths.vbar(x="scenario", top="deaths", width=0.5, color="#333333", source=deaths_src)

    def run():
        try:
            bed_count = validate_beds(beds.value)
            seed = validate_seed(seed_in.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        settings = OutbreakSettings.from_percent(coverage_pct=coverage.value, delay=delay.value,
                                                beds=bed_count, seed=seed)
        res = run_outbreak(settings)
        state_store["result"] = res
        storage["run"] = {"settings": settings, "result": res}
        c = res.counts
        day = c["day"]
        severe = c["severe"]
        curve_src.data = dict(day=day, infected=c["I"], severe=severe, beds=[bed_count] * len(day))
        # Shade only where severe cases exceed the beds: from the bed line up to the severe count.
        overflow_src.data = dict(day=day, lower=[float(bed_count)] * len(day),
                                 upper=[float(max(s, bed_count)) for s in severe])
        deaths_src.data = dict(scenario=["Current run"], deaths=[res.deaths])
        status.text = ok(f"{res.overflow_days} days with severe cases above {bed_count} beds; deaths {res.deaths}.")

    def refresh():
        if state_store["result"] is None:
            status.text = ok("Press Run to see the bed line.")

    def new_seed():
        import random
        seed_in.value = str(random.randint(0, 99999))
        run()

    run_btn.on_click(run)
    new_seed_btn.on_click(new_seed)

    panel = control_panel(("Run", [run_btn, new_seed_btn, seed_in]),
                          ("Hospital", [beds]),
                          ("Measures", [coverage, delay]),
                          ("Status", [status]))
    main = column(p, sizing_mode="stretch_width")
    layout = tab_layout(panel, main, p_deaths, intro="About one in seven infections needs a hospital bed. The line shows the beds; the shaded periods are when severe cases exceed them.")
    return layout, {"run": run, "refresh": refresh, "new_seed": new_seed}
