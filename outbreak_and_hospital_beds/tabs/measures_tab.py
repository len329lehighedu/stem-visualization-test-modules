"""Measures tab: vaccination, isolation, protected-people shields and the R readout."""
import random

from bokeh.models import ColumnDataSource, Button, Slider, TextInput, Toggle, Span, Whisker
from bokeh.plotting import figure
from bokeh.layouts import column
from bokeh.io import curdoc

from module_theme import (control_panel, tab_layout, status_div, ok, error)
from engine.settings import OutbreakSettings, N_PEOPLE
from engine.town import build_town
from engine.simulate import run_outbreak
from engine.metrics import observed_secondaries, r_effective, herd_threshold, protected_flags
from engine.validate import validate_seed

TAB = {"order": 20, "id": "measures", "title": "Add measures"}

STATE_COLORS = {0: "#4a7bd0", 1: "#d9473c", 2: "#9e9e9e", 3: "#3fa35b"}
# Ring colour contrasts with the blue susceptible dots: a dark amber outline, drawn thicker.
PROTECTED_COLOR = "#e67e00"
PROTECTED_RING_SIZE = 20
# Observed R is averaged over this many seeds so one run's chance does not contradict the formula.
R_SEEDS = 8


def measures_tab_layout(engine, storage):
    """Build the Measures tab. Returns (layout, actions)."""
    run_btn = Button(label="Run", button_type="primary")
    new_seed_btn = Button(label="New seed")
    seed_in = TextInput(title="Random seed", value="1")
    coverage = Slider(title="Vaccination coverage (% of town)", start=0, end=95, value=60, step=5)
    efficacy = Slider(title="Vaccine efficacy (%)", start=30, end=100, value=90, step=5)
    delay = Slider(title="Isolation delay (days after infectious)", start=0, end=14, value=2, step=1)
    compliance = Slider(title="Isolation compliance (%)", start=0, end=100, value=80, step=5)
    r0 = Slider(title="Reproduction number R0", start=0.5, end=6, value=3, step=0.1)
    inf_days = Slider(title="Infectious period (days)", start=2, end=14, value=5, step=1)
    show_protected = Toggle(label="Show protected people (shields)", button_type="warning", active=True)
    day_slider = Slider(title="Day", start=0, end=1, value=0, step=1)
    play = Toggle(label="Play", button_type="success")
    status = status_div()

    town = build_town(7, "spatial")
    pos = town.positions
    map_src = ColumnDataSource(dict(x=pos[:, 0], y=pos[:, 1], color=[STATE_COLORS[0]] * N_PEOPLE,
                                    state=["Susceptible"] * N_PEOPLE))
    halo_src = ColumnDataSource(dict(x=[], y=[]))
    ring_src = ColumnDataSource(dict(x=[], y=[]))
    curve_src = ColumnDataSource(dict(day=[], S=[], I=[], R=[], V=[]))
    bar_src = ColumnDataSource(dict(measure=["Observed (mean)", "Formula R_eff"], value=[0.0, 0.0],
                                    upper=[0.0, 0.0], lower=[0.0, 0.0],
                                    color=["#d9473c", "#4a7bd0"]))

    p_map = figure(title="Shields: vaccinated barriers and protected neighbours", sizing_mode="stretch_width", height=520,
                   tools="hover,pan,wheel_zoom,reset", tooltips=[("state", "@state")])
    p_map.scatter("x", "y", size=16, fill_alpha=0.25, line_color=None, color="#d9473c", source=halo_src)
    p_map.scatter("x", "y", size=9, color="color", alpha=0.9, source=map_src)
    p_map.scatter("x", "y", size=PROTECTED_RING_SIZE, fill_alpha=0, line_color=PROTECTED_COLOR,
                  line_width=2.5, source=ring_src)
    p_map.xaxis.visible = False
    p_map.yaxis.visible = False
    p_map.grid.visible = False

    p_curve = figure(title="Counts over time", sizing_mode="stretch_width", height=300,
                     x_axis_label="day", y_axis_label="number of people")
    p_curve.line("day", "S", color=STATE_COLORS[0], legend_label="Susceptible", source=curve_src, line_width=2)
    p_curve.line("day", "I", color=STATE_COLORS[1], legend_label="Infected", source=curve_src, line_width=2)
    p_curve.line("day", "R", color=STATE_COLORS[2], legend_label="Recovered", source=curve_src, line_width=2)
    p_curve.line("day", "V", color=STATE_COLORS[3], legend_label="Vaccinated (immune)", source=curve_src, line_width=2)
    p_curve.legend.location = "top_left"
    day_marker = Span(location=0, dimension="height", line_color="#333333", line_dash="dashed", line_width=1.5)
    p_curve.add_layout(day_marker)

    p_r = figure(title="Reproduction number: how many each case infects", sizing_mode="stretch_width", height=300,
                 x_range=["Observed (mean)", "Formula R_eff"], y_axis_label="reproduction number")
    p_r.vbar(x="measure", top="value", width=0.5, color="color", source=bar_src)
    p_r.add_layout(Whisker(source=bar_src, base="measure", upper="upper", lower="lower", line_color="#333333"))
    threshold_line = Span(location=1.0, dimension="width", line_color="#333333", line_dash="dashed", line_width=2)
    p_r.add_layout(threshold_line)

    state_store = {"result": None, "settings": None, "protected": None}

    def current_settings():
        return OutbreakSettings.from_percent(coverage_pct=coverage.value, efficacy_pct=efficacy.value,
                                            delay=delay.value, compliance_pct=compliance.value,
                                            r0=r0.value, infectious_days=inf_days.value,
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
                            state=[["Susceptible", "Infected", "Recovered", "Vaccinated (immune)"][int(c)] for c in codes])
        halo_src.data = dict(x=pos[infected, 0], y=pos[infected, 1])
        if show_protected.active and state_store["protected"] is not None:
            flags = state_store["protected"]
            ring_src.data = dict(x=pos[flags, 0], y=pos[flags, 1])
        else:
            ring_src.data = dict(x=[], y=[])
        day_marker.location = day
        if day_slider.value != day:
            day_slider.value = day

    def observed_r(settings, seed):
        """Mean and spread of observed secondaries over several seeds at the same settings."""
        values = []
        for k in range(R_SEEDS):
            res = run_outbreak(settings.with_changes(seed=seed + k))
            obs = observed_secondaries(res)
            if obs["n_cases"]:
                values.append(obs["mean"])
        if not values:
            return 0.0, 0.0
        mean = sum(values) / len(values)
        spread = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
        return float(mean), float(spread)

    def run():
        try:
            settings = current_settings()
        except ValueError as exc:
            status.text = error(str(exc))
            return
        res = run_outbreak(settings)
        flags = protected_flags(res, town)
        state_store["result"] = res
        state_store["settings"] = settings
        state_store["protected"] = flags
        storage["run"] = {"settings": settings, "result": res, "protected": flags}
        c = res.counts
        curve_src.data = dict(day=c["day"], S=c["S"], I=c["I"], R=c["R"], V=c["V"])
        obs_mean, obs_sd = observed_r(settings, settings.seed)
        formula = r_effective(settings)
        bar_src.data = dict(measure=[f"Observed (mean)", "Formula R_eff"],
                            value=[obs_mean, formula],
                            upper=[obs_mean + obs_sd, formula],
                            lower=[obs_mean - obs_sd, formula],
                            color=["#d9473c", "#4a7bd0"])
        threshold, above = herd_threshold(settings.r0, settings.vaccine_efficacy)
        day_slider.end = max(len(res.states) - 1, 1)
        day_slider.value = 0
        show_day(0)
        note = " Herd threshold is above 100% of the town here." if above else ""
        status.text = ok(f"Run done. Observed R mean of {R_SEEDS} seeds {obs_mean:.2f} (spread {obs_sd:.2f}); formula R_eff {formula:.2f}; herd threshold {threshold:.0%}.{note}")

    def refresh():
        if state_store["result"] is None:
            status.text = ok("Press Run to test the measures.")

    def new_seed():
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
                          ("Vaccination", [coverage, efficacy, show_protected]),
                          ("Isolation", [delay, compliance]),
                          ("Town", [r0, inf_days]),
                          ("Play", [day_slider, play, status]))
    main = column(p_map, p_curve, p_r, sizing_mode="stretch_width")
    layout = tab_layout(panel, main, intro="Vaccinate part of the town before the outbreak, then let cases stay home after a delay. Vaccinated people are immune barriers; unvaccinated neighbours of immune people are ringed in amber as protected. Red dots are infected; the dashed line on the curves marks the day shown.")
    return layout, {"run": run, "refresh": refresh, "new_seed": new_seed}
