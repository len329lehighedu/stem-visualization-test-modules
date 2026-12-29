"""Watch tab: the town map and state curves, played day by day."""
from bokeh.models import ColumnDataSource, Button, Slider, TextInput, Toggle, Div, Span, CheckboxButtonGroup
from bokeh.plotting import figure
from bokeh.layouts import column
from bokeh.io import curdoc

from module_theme import (control_panel, tab_layout, status_div, ok, error)
from engine.settings import OutbreakSettings, N_PEOPLE
from engine.town import build_town
from engine.simulate import run_outbreak
from engine.metrics import protected_flags
from engine.validate import validate_seed

TAB = {"order": 10, "id": "watch", "title": "Watch the spread"}

STATE_COLORS = {0: "#4a7bd0", 1: "#d9473c", 2: "#9e9e9e", 3: "#3fa35b"}
STATE_LABELS = {0: "Susceptible", 1: "Infected", 2: "Recovered", 3: "Vaccinated (immune)"}
PROTECTED_COLOR = "#f2c94c"


def watch_tab_layout(engine, storage):
    """Build the Watch tab. Returns (layout, actions)."""
    run_btn = Button(label="Run", button_type="primary")
    new_seed_btn = Button(label="New seed")
    seed_in = TextInput(title="Random seed", value="1")
    r0 = Slider(title="Reproduction number R0 (infections per case)", start=0.5, end=6, value=3, step=0.1)
    inf_days = Slider(title="Infectious period (days)", start=2, end=14, value=5, step=1)
    show_protected = Toggle(label="Show protected people (shields)", button_type="warning", active=False)
    day_slider = Slider(title="Day", start=0, end=1, value=0, step=1)
    play = Toggle(label="Play", button_type="success")
    status = status_div()

    town = build_town(7, "spatial")
    pos = town.positions
    map_src = ColumnDataSource(dict(x=pos[:, 0], y=pos[:, 1], color=[STATE_COLORS[0]] * N_PEOPLE,
                                    size=[9] * N_PEOPLE, state=[STATE_LABELS[0]] * N_PEOPLE))
    halo_src = ColumnDataSource(dict(x=[], y=[], size=[]))
    ring_src = ColumnDataSource(dict(x=[], y=[]))
    curve_src = ColumnDataSource(dict(day=[], S=[], I=[], R=[], V=[]))

    p_map = figure(title="The town: one dot per person", sizing_mode="stretch_width", height=520,
                   tools="hover,pan,wheel_zoom,reset", tooltips=[("state", "@state")])
    p_map.scatter("x", "y", size=16, fill_alpha=0.25, line_color=None, color="#d9473c", source=halo_src)
    p_map.scatter("x", "y", size=9, color="color", alpha=0.9, source=map_src)
    p_map.scatter("x", "y", size=16, fill_alpha=0, line_color=PROTECTED_COLOR, line_width=2, source=ring_src)
    p_map.xaxis.visible = False
    p_map.yaxis.visible = False
    p_map.grid.visible = False

    p_curve = figure(title="Counts over time", sizing_mode="stretch_width", height=520,
                     x_axis_label="day", y_axis_label="number of people")
    p_curve.yaxis.ticker.desired_num_ticks = 8
    p_curve.line("day", "S", color=STATE_COLORS[0], legend_label="Susceptible", source=curve_src, line_width=2)
    p_curve.line("day", "I", color=STATE_COLORS[1], legend_label="Infected", source=curve_src, line_width=2)
    p_curve.line("day", "R", color=STATE_COLORS[2], legend_label="Recovered", source=curve_src, line_width=2)
    p_curve.line("day", "V", color=STATE_COLORS[3], legend_label="Vaccinated (immune)", source=curve_src, line_width=2)
    p_curve.legend.location = "top_left"
    day_marker = Span(location=0, dimension="height", line_color="#333333", line_dash="dashed", line_width=1.5)
    p_curve.add_layout(day_marker)

    state_store = {"result": None, "protected": None}

    def current_settings():
        return OutbreakSettings.from_percent(r0=r0.value, infectious_days=inf_days.value,
                                            seed=validate_seed(seed_in.value))

    def show_day(day):
        res = state_store["result"]
        if res is None:
            return
        day = int(min(max(day, 0), len(res.states) - 1))
        codes = res.states[day]
        infected = codes == 1
        map_src.data = dict(x=pos[:, 0], y=pos[:, 1],
                            color=[STATE_COLORS[int(c)] for c in codes],
                            size=[9] * N_PEOPLE,
                            state=[STATE_LABELS[int(c)] for c in codes])
        halo_src.data = dict(x=pos[infected, 0], y=pos[infected, 1],
                             size=[16 + 6 * ((day % 2) == 0)] * int(infected.sum()))
        if show_protected.active and state_store["protected"] is not None:
            flags = state_store["protected"]
            ring_src.data = dict(x=pos[flags, 0], y=pos[flags, 1])
        else:
            ring_src.data = dict(x=[], y=[])
        day_marker.location = day
        if day_slider.value != day:
            day_slider.value = day

    def run():
        try:
            settings = current_settings()
        except ValueError as exc:
            status.text = error(str(exc))
            return
        res = run_outbreak(settings)
        state_store["result"] = res
        state_store["protected"] = protected_flags(res, town)
        storage["run"] = {"settings": settings, "result": res}
        c = res.counts
        curve_src.data = dict(day=c["day"], S=c["S"], I=c["I"], R=c["R"], V=c["V"])
        day_slider.end = max(len(res.states) - 1, 1)
        day_slider.value = 0
        show_day(0)
        status.text = ok(f"Run finished after {len(res.states)-1} days, final size {res.final_size}.")

    def refresh():
        if state_store["result"] is None:
            status.text = ok("Press Run to watch the outbreak.")

    def new_seed():
        import random
        seed_in.value = str(random.randint(0, 99999))
        run()

    def on_day(attr, old, new):
        show_day(int(new))

    def on_protected(attr, old, new):
        show_day(day_slider.value)

    def step():
        res = state_store["result"]
        if res is None:
            return
        nxt = (day_slider.value + 1) % len(res.states)
        day_slider.value = nxt
        show_day(nxt)

    periodic = {"cb": None}

    def on_play(attr, old, new):
        doc = curdoc()
        if new:
            periodic["cb"] = doc.add_periodic_callback(step, 150)
        elif periodic["cb"] is not None:
            doc.remove_periodic_callback(periodic["cb"])
            periodic["cb"] = None

    run_btn.on_click(run)
    new_seed_btn.on_click(new_seed)
    day_slider.on_change("value", on_day)
    show_protected.on_change("active", on_protected)
    play.on_change("active", on_play)

    panel = control_panel(("Run", [run_btn, new_seed_btn, seed_in]),
                          ("Town", [r0, inf_days]),
                          ("Shields", [show_protected]),
                          ("Play", [day_slider, play, status]))
    legend = Div(text="<p>Blue: susceptible. Red: infected (pulsing). Grey: recovered. Green: vaccinated and immune. Ringed: unvaccinated people shielded by an immune neighbour.</p>")
    layout = tab_layout(panel, column(p_map, p_curve, sizing_mode="stretch_width"), intro="Press Run to see the outbreak happen person by person. The dashed line on the curves marks the day shown on the map.", below=[legend])
    return layout, {"run": run, "refresh": refresh, "new_seed": new_seed}
