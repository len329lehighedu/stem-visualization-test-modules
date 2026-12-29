"""Edges & scaling tab: border handling, clip or rescale, raw histogram."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Select, Div, LinearColorMapper, ColorBar, BasicTicker
from bokeh.plotting import figure

from engine.convolution import correlate3x3, output_scaling, BORDER_MODES, SCALING_MODES
from engine.presets import preset_kernel, starting_picture, DEFAULT_PRESET
from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok

TAB = {"title": "Edges & scaling", "order": 30}


def _state(storage):
    return storage.setdefault("filter", {
        "picture": starting_picture(),
        "kernel": preset_kernel(DEFAULT_PRESET),
        "border": "zero",
        "scaling": "clip",
    })


def _set_image(source, values):
    source.data = {"image": [values], "x": [0], "y": [0], "dw": [16], "dh": [16]}


def edges_scaling_tab_layout(engine, storage):
    """Return (layout, actions) for the Edges & scaling tab."""
    state = _state(storage)
    border_select = Select(title="Border handling", value=state["border"],
                           options=list(BORDER_MODES), width=CONTROL_WIDTH)
    scaling_select = Select(title="Output scaling", value=state["scaling"],
                            options=list(SCALING_MODES), width=CONTROL_WIDTH)
    status = status_div()

    out_source = ColumnDataSource(data={"image": [], "x": [], "y": [], "dw": [], "dh": []})
    diff_source = ColumnDataSource(data={"image": [], "x": [], "y": [], "dw": [], "dh": []})
    hist_source = ColumnDataSource(data={"left": [], "right": [], "top": []})

    out_plot = figure(title="Scaled output", sizing_mode="stretch_width", height=MAIN_HEIGHT,
                      x_range=(-0.5, 15.5), y_range=(15.5, -0.5), toolbar_location=None)
    out_plot.xaxis.axis_label = "column"
    out_plot.yaxis.axis_label = "row"
    out_plot.image(image="image", x="x", y="y", dw="dw", dh="dh", source=out_source,
                   palette="Greys256")

    diff_mapper = LinearColorMapper(palette="RdBu11", low=-1, high=1)
    diff_plot = figure(title="Difference from zero padding", sizing_mode="stretch_width",
                       height=DIAGNOSTIC_HEIGHT, x_range=(-0.5, 15.5), y_range=(15.5, -0.5),
                       toolbar_location=None)
    diff_plot.xaxis.axis_label = "column"
    diff_plot.yaxis.axis_label = "row"
    diff_plot.image(image="image", x="x", y="y", dw="dw", dh="dh", source=diff_source,
                    color_mapper=diff_mapper)
    diff_plot.add_layout(ColorBar(color_mapper=diff_mapper, title="raw difference",
                                  ticker=BasicTicker()), "right")

    hist_plot = figure(title="Raw output values", sizing_mode="stretch_width",
                       height=DIAGNOSTIC_HEIGHT, toolbar_location=None)
    hist_plot.xaxis.axis_label = "raw output value"
    hist_plot.yaxis.axis_label = "count"
    hist_plot.quad(left="left", right="right", bottom=0, top="top", source=hist_source)
    note = Div(text="", width=CONTROL_WIDTH)

    def refresh():
        pic = state["picture"]
        kernel = state["kernel"]
        raw = correlate3x3(pic, kernel, state["border"])
        disp = output_scaling(raw, state["scaling"])
        _set_image(out_source, np.nan_to_num(disp, nan=0.0))
        zero_raw = correlate3x3(pic, kernel, "zero")
        diff = np.where(np.isfinite(raw), raw - zero_raw, np.nan)
        _set_image(diff_source, np.nan_to_num(diff, nan=0.0))
        finite_diff = diff[np.isfinite(diff)]
        span = float(np.max(np.abs(finite_diff))) if finite_diff.size else 1.0
        span = span if span > 0 else 1.0
        diff_mapper.low = -span
        diff_mapper.high = span
        finite = raw[np.isfinite(raw)]
        counts, edges = np.histogram(finite, bins=20) if finite.size else (np.array([]), np.array([]))
        hist_source.data = {"left": edges[:-1].tolist(), "right": edges[1:].tolist(),
                            "top": counts.tolist()}
        outside = int(np.sum((finite < 0) | (finite > 255)))
        note.text = f"<b>{outside}</b> raw results fall outside 0..255."

    def on_border(attr, old, new):
        state["border"] = new
        status.text = ok(f"Border mode: {new}.")
        refresh()

    def on_scaling(attr, old, new):
        state["scaling"] = new
        status.text = ok(f"Scaling: {new}.")
        refresh()

    border_select.on_change("value", on_border)
    scaling_select.on_change("value", on_scaling)

    layout = row(
        column(section_label("Controls"), border_select, scaling_select, note, status,
               width=CONTROL_WIDTH + 20),
        column(section_label("Scaled output"), out_plot,
               row(diff_plot, hist_plot, sizing_mode="stretch_width"), sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    refresh()
    actions = {"train": refresh, "refresh": refresh}
    return layout, actions
