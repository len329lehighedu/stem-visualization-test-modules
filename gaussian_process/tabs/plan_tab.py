"""Plan tab: choose the next measurement from the sd plot and measure it."""
import numpy as np
from bokeh.events import Tap
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Button, Toggle, TextInput, Div
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, error, COLORS
from engine import checks, gp
from tabs._common import get_session, error_text, ok_text, band_data, zone_data, draw_zones

TAB = {"title": "Plan", "order": 2}
BAND_COLOR = "#7fb3e0"  # the light blue band of the Test tab, one meaning in every tab
SUGGEST_DEFAULT = None  # set from the posterior at first refresh


def plan_tab_layout(engine, storage):
    """Build the Plan tab; returns (layout, actions)."""
    session = get_session(engine, storage)
    storage.setdefault("length_scale", 30.0)
    storage.setdefault("noise_sd", 0.1)
    if "next_temperature" not in storage:
        fit0 = session.fit(storage["length_scale"], storage["noise_sd"])
        storage["next_temperature"] = float(fit0["suggested"])
    next_input = TextInput(title="Next measurement temperature (K, 280-400)",
                           value=f"{storage['next_temperature']:.1f}")
    suggest = Toggle(label="Show suggested point (largest uncertainty)", active=False)
    measure_btn = Button(label="Measure at selected temperature", button_type="primary")
    budget = Div(text="")
    status = status_div()

    before_src = ColumnDataSource(dict(x=[], y=[]))
    after_src = ColumnDataSource(dict(x=[], y=[]))
    points_src = ColumnDataSource(dict(x=[], y=[]))
    sel_src = ColumnDataSource(dict(x=[], y=[]))
    sug_src = ColumnDataSource(dict(x=[], y=[]))
    zone_src = ColumnDataSource(dict(left=[], right=[]))
    band_src = ColumnDataSource(dict(x=[], lower=[], upper=[]))
    mean_src = ColumnDataSource(dict(x=[], mean=[]))
    rate_pts_src = ColumnDataSource(dict(x=[], y=[]))

    p = figure(title="Where is the prediction least certain? (click to select)",
               x_axis_label="Temperature (K)", y_axis_label="Posterior sd (rate units)",
               x_range=(260, 420), height=340, y_range=(0, 1), tools="tap,pan,wheel_zoom,reset")
    draw_zones(p, zone_src)
    p.line(x="x", y="y", source=before_src, line_width=2, color=BAND_COLOR,
           legend_label="sd now")
    p.line(x="x", y="y", source=after_src, line_dash="dashed", line_width=4,
           color="#c2185b", legend_label="sd after selected measurement")
    p.scatter(x="x", y="y", source=sel_src, size=12, marker="diamond", color="#d62728",
              legend_label="selected")
    p.scatter(x="x", y="y", source=sug_src, size=12, marker="circle_cross", color="#2ca02c",
              legend_label="suggested")
    p.scatter(x="x", y="y", source=points_src, size=6, color=COLORS["train"],
              legend_label="measurements")
    p.legend.click_policy = "hide"

    q = figure(title="Mean and band at the chosen temperature", x_axis_label="Temperature (K)",
               y_axis_label="Rate (arbitrary units)", x_range=(260, 420), height=340)
    draw_zones(q, zone_src)
    q.varea(x="x", y1="lower", y2="upper", source=band_src, fill_color=BAND_COLOR,
            fill_alpha=0.35, legend_label="95% band")
    draw_model(q, mean_src, "x", "mean", "Posterior mean")
    draw_points(q, rate_pts_src, "x", "y", "Measurements")

    def current_settings():
        """Length and noise shared with the Fit tab through storage."""
        return storage["length_scale"], storage["noise_sd"]

    def set_selected(value):
        """Validate and store the selected temperature, or show an error and keep the old one."""
        try:
            T = checks.validate_temperature(value)
        except ValueError as exc:
            status.text = error_text(str(exc))
            next_input.value = f"{storage['next_temperature']:.1f}"
            return False
        storage["next_temperature"] = T
        next_input.value = f"{T:.1f}"
        return True

    def on_text(attr, old, new):
        """Text fallback for the selected temperature."""
        if set_selected(new):
            refresh()

    def on_tap(event):
        """Click on the sd plot selects a temperature."""
        if set_selected(event.x):
            refresh()

    def refresh():
        """Redraw sd before/after, markers and the mean plot at current settings."""
        length, noise = current_settings()
        try:
            fit = session.fit(length, noise)
            T = storage["next_temperature"]
            after = session.sd_after_selected(T, length, noise)
        except ValueError as exc:
            status.text = error_text(str(exc))
            return
        grid = fit["temperature"]
        sd_now = fit["sd"]
        top = max(float(np.max(sd_now)), float(np.max(after)), 1e-9) * 1.1
        p.y_range.start, p.y_range.end = 0.0, top
        before_src.data = dict(x=grid, y=sd_now)
        after_src.data = dict(x=grid, y=after)
        points_src.data = dict(x=session.temps, y=[0.0] * len(session.temps))
        sel_src.data = dict(x=[T], y=[float(np.interp(T, grid, sd_now))])
        if suggest.active:
            sug_src.data = dict(x=[fit["suggested"]],
                                y=[float(np.interp(fit["suggested"], grid, sd_now))])
        else:
            sug_src.data = dict(x=[], y=[])
        zone_src.data = zone_data(gp.extrapolation_zone(session.temps))
        band_src.data = band_data(fit)
        mean_src.data = dict(x=grid, mean=fit["mean"])
        rate_pts_src.data = dict(x=session.temps, y=session.rates)
        lo = min(float(min(session.rates)), float(min(fit["lower"])))
        hi = max(float(max(session.rates)), float(max(fit["upper"])))
        pad = 0.1 * max(hi - lo, 1e-6)
        q.y_range.start, q.y_range.end = lo - pad, hi + pad
        budget.text = f"Measurements left in budget: {session.budget_left()}"
        measure_btn.disabled = session.budget_left() <= 0
        status.text = ok_text("Plan updated.")

    def measure():
        """Add a measurement at the selected temperature and refresh the other tabs."""
        try:
            session.add_measurement(storage["next_temperature"])
        except ValueError as exc:
            status.text = error_text(str(exc))
            return
        refresh()
        for other in storage.get("on_measure", []):
            other()

    p.on_event(Tap, on_tap)
    next_input.on_change("value", on_text)
    suggest.on_change("active", lambda attr, old, new: refresh())
    measure_btn.on_click(measure)
    storage.setdefault("on_measure", []).append(refresh)
    refresh()

    panel = control_panel(
        ("Next measurement", [next_input, suggest, measure_btn, budget]),
        ("Status", [status]),
    )
    layout = tab_layout(panel, column(p, q, sizing_mode="stretch_width"),
                        intro="Click the top plot to choose a temperature, then press Measure. The band narrows most where it was widest.")
    actions = {"measure": measure, "refresh": refresh}
    return layout, actions
