"""Fit tab: data, fit with band, length scale and noise sliders."""
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Button, Toggle, Slider, TableColumn, DataTable
from bokeh.models.widgets.tables import NumberFormatter
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, error, COLORS
from engine import checks, gp, simulate
from engine.run import OVERFIT_PRESET
from tabs._common import get_session, error_text, ok_text, band_data, zone_data, draw_zones

TAB = {"title": "Fit", "order": 1}
BAND_COLOR = "#7fb3e0"  # the light blue band of the Test tab, one meaning in every tab


def fit_tab_layout(engine, storage):
    """Build the Fit tab; returns (layout, actions)."""
    session = get_session(engine, storage)
    storage.setdefault("length_scale", 30.0)
    storage.setdefault("noise_sd", 0.1)
    length = Slider(title="Length scale (K)", start=5, end=150, value=storage["length_scale"], step=1)
    noise = Slider(title="Noise sd (rate units)", start=0.005, end=0.5, value=storage["noise_sd"], step=0.005)
    overfit_btn = Button(label="Overfitting demo (length 5 K, noise 0.005)", button_type="warning")
    measure_btn = Button(label="Measure at selected temperature", button_type="primary")
    reveal = Toggle(label="Reveal hidden true curve", active=False)
    status = status_div()

    table_src = ColumnDataSource(dict(temperature=[], rate=[]))
    table = DataTable(
        source=table_src,
        columns=[
            TableColumn(field="temperature", title="Temperature (K)",
                        formatter=NumberFormatter(format="0.0")),
            TableColumn(field="rate", title="Rate", formatter=NumberFormatter(format="0.000")),
        ],
        height=200, width=320,
    )
    points_src = ColumnDataSource(dict(x=[], y=[]))
    band_src = ColumnDataSource(dict(x=[], lower=[], upper=[]))
    mean_src = ColumnDataSource(dict(x=[], mean=[]))
    true_src = ColumnDataSource(dict(x=[], y=[]))
    zone_src = ColumnDataSource(dict(left=[], right=[]))

    p = figure(title="Rate vs temperature", x_axis_label="Temperature (K)",
               y_axis_label="Rate (arbitrary units)", x_range=(260, 420), height=420)
    draw_zones(p, zone_src)
    band = p.varea(x="x", y1="lower", y2="upper", source=band_src, fill_color=BAND_COLOR,
                   fill_alpha=0.35, legend_label="95% band")
    mean_line = draw_model(p, mean_src, "x", "mean", "Posterior mean")
    true_line = p.line(x="x", y="y", source=true_src, line_color="#222", line_dash="dashed",
                       legend_label="Hidden true curve")
    dots = draw_points(p, points_src, "x", "y", "Measurements")
    true_line.visible = False

    def refresh():
        """Redraw the fit and table from the session at the current settings."""
        try:
            fit = session.fit(length.value, noise.value)
        except ValueError as exc:
            status.text = error_text(str(exc))
            return
        temps, rates = session.temps, session.rates
        table_src.data = dict(temperature=list(temps), rate=list(rates))
        points_src.data = dict(x=list(temps), y=list(rates))
        band_src.data = band_data(fit)
        mean_src.data = dict(x=fit["temperature"], mean=fit["mean"])
        true_src.data = dict(x=fit["temperature"], y=simulate.true_rate(fit["temperature"]))
        zone_src.data = zone_data(gp.extrapolation_zone(temps))
        lo = min(float(min(rates)), float(min(fit["lower"])))
        hi = max(float(max(rates)), float(max(fit["upper"])))
        pad = 0.1 * max(hi - lo, 1e-6)
        p.y_range.start, p.y_range.end = lo - pad, hi + pad
        status.text = ok_text(f"Fit updated. Measurements: {len(temps)}.")
        measure_btn.disabled = session.budget_left() <= 0

    def refresh_others():
        """Run the refresh of every other tab, so a settings change reaches Plan and Test."""
        for other in storage.get("on_measure", []):
            other()

    def on_settings(attr, old, new):
        """Live update when a slider moves; the settings are shared with the other tabs."""
        storage["length_scale"] = length.value
        storage["noise_sd"] = noise.value
        refresh()
        refresh_others()

    def set_overfit():
        """Overfitting demo: length 5 K, noise 0.005 (both slider minimums)."""
        length.value, noise.value = OVERFIT_PRESET
        storage["length_scale"], storage["noise_sd"] = OVERFIT_PRESET
        refresh()
        refresh_others()

    def measure():
        """Add a noisy measurement at the Plan tab's selected temperature."""
        selected = storage.get("next_temperature", 340.0)
        try:
            session.add_measurement(selected)
        except ValueError as exc:
            status.text = error_text(str(exc))
            return
        refresh()
        refresh_others()

    def toggle_truth(attr, old, new):
        """Show or hide the hidden true curve."""
        true_line.visible = bool(new)

    length.on_change("value", on_settings)
    noise.on_change("value", on_settings)
    overfit_btn.on_click(set_overfit)
    measure_btn.on_click(measure)
    reveal.on_change("active", toggle_truth)
    storage.setdefault("on_measure", []).append(refresh)
    measure_btn.disabled = session.budget_left() <= 0
    refresh()

    panel = control_panel(
        ("Model", [length, noise, overfit_btn]),
        ("Data", [table, measure_btn, reveal]),
        ("Status", [status]),
    )
    layout = tab_layout(panel, column(p, sizing_mode="stretch_width"), intro="Blue points are measurements; the blue band is uncertainty about the underlying rate.")
    actions = {"measure": measure, "overfit": set_overfit, "refresh": refresh}
    return layout, actions
