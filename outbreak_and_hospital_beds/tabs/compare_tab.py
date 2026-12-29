"""Compare tab: pin two scenarios and read them side by side."""
from bokeh.models import ColumnDataSource, Button, Slider, TextInput, DataTable, TableColumn, NumberFormatter
from bokeh.plotting import figure
from bokeh.layouts import column, row

from module_theme import control_panel, tab_layout, status_div, ok, error
from engine.settings import OutbreakSettings
from engine.simulate import run_outbreak
from engine.metrics import final_size, peak
from engine.validate import validate_beds, validate_seed

TAB = {"order": 40, "id": "compare", "title": "Compare two scenarios"}


def compare_tab_layout(engine, storage):
    """Build the Compare tab. Returns (layout, actions)."""
    run_btn = Button(label="Run scenario", button_type="primary")
    pin_a_btn = Button(label="Pin as A")
    pin_b_btn = Button(label="Pin as B")
    clear_btn = Button(label="Clear pins")
    seed_in = TextInput(title="Random seed", value="1")
    coverage = Slider(title="Vaccination coverage (% of town)", start=0, end=95, value=0, step=5)
    delay = Slider(title="Isolation delay (days after infectious)", start=0, end=14, value=14, step=1)
    beds = Slider(title="Hospital beds (whole number, 1 to 100)", start=1, end=100, value=15, step=1)
    status = status_div()

    current = {"result": None}
    storage.setdefault("pins", {})  # only the scenarios that were pinned: key "A" or "B" -> {"settings", "result"}

    src_a = ColumnDataSource(dict(day=[], infected=[]))
    src_b = ColumnDataSource(dict(day=[], infected=[]))
    table_src = ColumnDataSource(dict(scenario=[], final_size=[], peak_infected=[], peak_day=[], deaths=[]))

    p_a = figure(title="Scenario A: infected", width=380, height=300, x_axis_label="day",
                 y_axis_label="infected people")
    p_a.line("day", "infected", color="#4a7bd0", source=src_a, line_width=2)
    p_b = figure(title="Scenario B: infected", width=380, height=300, x_axis_label="day",
                 y_axis_label="infected people")
    p_b.line("day", "infected", color="#d9473c", source=src_b, line_width=2)

    columns = [TableColumn(field="scenario", title="Scenario"),
               TableColumn(field="final_size", title="Final size", formatter=NumberFormatter(format="0")),
               TableColumn(field="peak_infected", title="Peak infected", formatter=NumberFormatter(format="0")),
               TableColumn(field="peak_day", title="Peak day", formatter=NumberFormatter(format="0")),
               TableColumn(field="deaths", title="Deaths", formatter=NumberFormatter(format="0"))]
    table = DataTable(source=table_src, columns=columns, width=620, height=150)

    def describe(settings):
        return f"coverage {settings.vaccination_coverage:.0%}, delay {settings.isolation_delay_days}, beds {settings.hospital_beds}"

    def run():
        try:
            beds_val = validate_beds(beds.value)
            seed = validate_seed(seed_in.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        settings = OutbreakSettings.from_percent(coverage_pct=coverage.value, delay=delay.value,
                                                beds=beds_val, seed=seed)
        res = run_outbreak(settings)
        current["result"] = (settings, res)
        status.text = ok(f"Scenario ready ({describe(settings)}). Pin it as A or B.")

    def _pin(key):
        if current["result"] is None:
            status.text = error("Run a scenario before pinning it.")
            return
        settings, res = current["result"]
        storage["pins"][key] = {"settings": settings, "result": res}
        redraw()
        status.text = ok(f"Pinned as {key}.")

    def pin_a():
        _pin("A")

    def pin_b():
        _pin("B")

    def clear():
        storage["pins"] = {}
        redraw()
        status.text = ok("Pins cleared.")

    def redraw():
        rows = dict(scenario=[], final_size=[], peak_infected=[], peak_day=[], deaths=[])
        for key in ("A", "B"):
            pin = storage["pins"].get(key)
            if pin is None:
                continue
            res = pin["result"]
            pk, pd = peak(res)
            rows["scenario"].append(f"{key}: {describe(pin['settings'])}")
            rows["final_size"].append(final_size(res))
            rows["peak_infected"].append(pk)
            rows["peak_day"].append(pd)
            rows["deaths"].append(res.deaths)
        table_src.data = rows
        for key, src in (("A", src_a), ("B", src_b)):
            pin = storage["pins"].get(key)
            if pin is None:
                src.data = dict(day=[], infected=[])
            else:
                c = pin["result"].counts
                src.data = dict(day=c["day"], infected=c["I"])

    def refresh():
        redraw()

    run_btn.on_click(run)
    pin_a_btn.on_click(pin_a)
    pin_b_btn.on_click(pin_b)
    clear_btn.on_click(clear)

    panel = control_panel(("Scenario", [run_btn, pin_a_btn, pin_b_btn, clear_btn, seed_in]),
                          ("Settings", [coverage, delay, beds]),
                          ("Status", [status]))
    main = column(row(p_a, p_b, sizing_mode="stretch_width"), sizing_mode="stretch_width")
    layout = tab_layout(panel, main, table, intro="Set up scenario A, pin it, then set up scenario B and pin it. Both pinned runs appear side by side with their final size and peak.")
    return layout, {"run": run, "pin_a": pin_a, "pin_b": pin_b, "clear": clear, "refresh": refresh}
