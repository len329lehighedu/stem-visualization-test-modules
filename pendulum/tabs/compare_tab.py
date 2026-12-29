"""Compare tab: small-angle and true periods side by side, live."""
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Div, LabelSet, Slider, Span
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error
from plot_colors import SERIES

TAB = {"title": "Compare", "order": 1}

INTRO = ("Drag the length and starting angle. Look at how far the small-angle period sits "
         "from the true period.")


def compare_tab_layout(engine, storage):
    """Build the Compare tab; returns (layout, actions)."""
    length = Slider(start=0.1, end=10.0, value=1.0, step=0.1, title="Length L (m)",
                    width=CONTROL_WIDTH)
    angle = Slider(start=1, end=170, value=30, step=1,
                   title="Starting angle \u03b80 (degrees)", width=CONTROL_WIDTH)
    status = status_div()
    intro = Div(text=f"<p>{INTRO}</p>", width=CONTROL_WIDTH)

    # Bars start at zero so the true period and the small-angle period are compared honestly.
    # The explicit gap is shown as its own bar, so the difference is visible.
    bar_source = ColumnDataSource(data={"period": ["small-angle T0", "true T"],
                                        "value": [0.0, 0.0],
                                        "color": [SERIES["small"], SERIES["true"]],
                                        "label": ["", ""]})
    p_bar = figure(x_range=["small-angle T0", "true T"], height=MAIN_HEIGHT,
                   title="Periods at these settings", toolbar_location=None,
                   sizing_mode="stretch_width")
    p_bar.vbar(x="period", top="value", width=0.5, color="color", source=bar_source)
    p_bar.add_layout(LabelSet(x="period", y="value", text="label", source=bar_source,
                              text_align="center", y_offset=4, text_font_size="12px"))
    p_bar.yaxis.axis_label = "period (s)"
    p_bar.y_range.start = 0.0

    readout_source = ColumnDataSource(data={"label": ["error"], "value": [0.0],
                                            "text": [""]})
    p_read = figure(x_range=["error"], height=DIAGNOSTIC_HEIGHT,
                    title="Signed percent error at this angle", toolbar_location=None,
                    sizing_mode="stretch_width")
    p_read.vbar(x="label", top="value", width=0.4, color=SERIES["error"], source=readout_source)
    p_read.add_layout(LabelSet(x="label", y="value", text="text", source=readout_source,
                               text_align="center", y_offset=4, text_font_size="12px"))
    p_read.yaxis.axis_label = "error (%)"
    tol_pos = Span(location=1.0, dimension="width", line_color=SERIES["marker"],
                   line_dash="dashed", line_width=1)
    tol_neg = Span(location=-1.0, dimension="width", line_color=SERIES["marker"],
                   line_dash="dashed", line_width=1)
    p_read.add_layout(tol_pos)
    p_read.add_layout(tol_neg)

    def update():
        try:
            length_m = engine.validate_length(length.value)
            theta = engine.validate_angle(angle.value)
            t_small = engine.small_angle_period(length_m)
            t_true = engine.true_period(length_m, theta)
            err = engine.percent_error(length_m, theta)
            ratio = t_true / t_small
            bar_source.data = {"period": ["small-angle T0", "true T"],
                               "value": [t_small, t_true],
                               "color": [SERIES["small"], SERIES["true"]],
                               "label": [f"{t_small:.3f} s",
                                         f"{t_true:.3f} s (x{ratio:.2f})"]}
            p_bar.y_range.end = max(t_small, t_true) * 1.25
            readout_source.data = {"label": ["error"], "value": [err],
                                   "text": [f"{err:.1f}%"]}
            status.text = ok(f"Valid: L = {length_m:.2f} m, theta0 = {theta:.0f} degrees.")
        except ValueError as exc:
            status.text = error(str(exc))

    def refresh():
        update()

    length.on_change("value", lambda attr, old, new: update())
    angle.on_change("value", lambda attr, old, new: update())

    layout = row(
        column(intro, length, angle, status, width=CONTROL_WIDTH + 20),
        column(p_bar, section_label("Diagnostic"), p_read, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    update()
    return layout, {"update": update, "refresh": refresh}
