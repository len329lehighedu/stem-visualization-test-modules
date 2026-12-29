"""Draw & filter tab: draw the picture, choose a kernel, see the filtered result."""

import numpy as np
from bokeh.layouts import column, row, gridplot
from bokeh.models import (ColumnDataSource, Div, Select, TextInput, Button,
                          LinearColorMapper, ColorBar, BasicTicker)
from bokeh.plotting import figure

from engine.check_input import parse_kernel
from engine.presets import DEFAULT_PRESET, find_preset, preset_kernel
from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error

TAB = {"title": "Draw & filter", "order": 10}
CELL_PX = 22


def _state(storage):
    """Per-session state dict: picture, kernel, border and scaling settings."""
    from engine.presets import starting_picture
    if "filter" not in storage:
        storage["filter"] = {
            "picture": starting_picture(),
            "kernel": preset_kernel(DEFAULT_PRESET),
            "border": "zero",
            "scaling": "clip",
        }
    return storage["filter"]


def _image_figure(title, height):
    p = figure(title=title, sizing_mode="stretch_width", height=height, x_range=(-0.5, 15.5),
               y_range=(15.5, -0.5), toolbar_location=None)
    p.xaxis.axis_label = "column"
    p.yaxis.axis_label = "row"
    return p


def _draw_image(plot, source, values):
    plot.renderers = []
    source.data = {"image": [values], "x": [0], "y": [0], "dw": [16], "dh": [16]}
    plot.image(image="image", x="x", y="y", dw="dw", dh="dh", source=source,
               palette="Greys256", level="image")


def filter_tab_layout(engine, storage):
    """Return (layout, actions) for the Draw & filter tab."""
    from engine.convolution import correlate3x3, output_scaling, kernel_sum_note

    state = _state(storage)
    if state["picture"] is None:
        state["picture"] = engine.starting_picture()

    # Clickable 16x16 cell grid: one square per pixel, black or white.
    cell_source = ColumnDataSource(data={"x": [], "y": [], "color": [], "row": [], "col": []})
    grid_plot = figure(title="Click a cell to toggle black and white", sizing_mode="stretch_width",
                       height=16 * CELL_PX + 60, x_range=(-0.5, 15.5), y_range=(15.5, -0.5),
                       tools="tap", toolbar_location=None)
    grid_plot.xaxis.axis_label = "column"
    grid_plot.yaxis.axis_label = "row"
    grid_plot.rect(x="x", y="y", width=1, height=1, fill_color="color", line_color="#b8c2cc",
                   source=cell_source)

    preset_select = Select(title="Kernel preset", value=find_preset(state["kernel"]),
                           options=["blur", "sharpen", "edge", "custom"], width=CONTROL_WIDTH)
    kernel_input = TextInput(title="Nine kernel numbers (row-major, comma separated)",
                             value=",".join(f"{v:g}" for v in state["kernel"].ravel()),
                             width=CONTROL_WIDTH)
    kernel_sum_div = Div(text="", width=CONTROL_WIDTH)
    status = status_div()

    filtered_source = ColumnDataSource(data={"image": [], "x": [], "y": [], "dw": [], "dh": []})
    original_source = ColumnDataSource(data={"image": [], "x": [], "y": [], "dw": [], "dh": []})
    filtered_plot = _image_figure("Filtered picture", MAIN_HEIGHT)
    original_plot = _image_figure("Original picture", MAIN_HEIGHT)

    def fill_cells():
        pic = state["picture"]
        xs, ys, colors, rows, cols = [], [], [], [], []
        for r in range(16):
            for c in range(16):
                xs.append(c)
                ys.append(r)
                colors.append("#000000" if pic[r, c] == 0.0 else "#ffffff")
                rows.append(r)
                cols.append(c)
        cell_source.data = {"x": xs, "y": ys, "color": colors, "row": rows, "col": cols}

    def refresh():
        pic = state["picture"]
        raw = correlate3x3(pic, state["kernel"], state["border"])
        disp = output_scaling(raw, state["scaling"])
        disp = np.nan_to_num(disp, nan=0.0)
        _draw_image(filtered_plot, filtered_source, disp)
        _draw_image(original_plot, original_source, pic)
        total = float(state["kernel"].sum())
        kernel_sum_div.text = f"<b>Kernel sum = {total:g}.</b> {kernel_sum_note(total)}"
        preset_select.value = find_preset(state["kernel"])
        fill_cells()

    def toggle_cell(r, c):
        pic = state["picture"]
        pic[r, c] = 0.0 if pic[r, c] == 255.0 else 255.0
        status.text = ok(f"Cell ({r},{c}) toggled.")
        refresh()

    def on_tap(attr, old, new):
        idx = new.get("1d", {}).get("indices", [])
        if not idx:
            return
        i = idx[0]
        r = cell_source.data["row"][i]
        c = cell_source.data["col"][i]
        toggle_cell(int(r), int(c))

    cell_source.selected.on_change("indices", lambda attr, old, new: on_tap(attr, old, {"1d": {"indices": new}}))

    def apply_preset():
        name = preset_select.value
        if name == "custom":
            status.text = ok("Custom kernel: edit the nine numbers.")
            return
        state["kernel"] = preset_kernel(name)
        kernel_input.value = ",".join(f"{v:g}" for v in state["kernel"].ravel())
        status.text = ok(f"Preset '{name}' loaded.")
        refresh()

    def apply_kernel():
        try:
            new_kernel = parse_kernel(kernel_input.value)
        except ValueError as exc:
            status.text = error(str(exc) + " Last valid kernel kept.")
            return
        state["kernel"] = new_kernel
        status.text = ok("Kernel updated.")
        refresh()

    preset_select.on_change("value", lambda attr, old, new: apply_preset())
    kernel_input.on_change("value", lambda attr, old, new: apply_kernel())

    layout = row(
        column(section_label("Draw grid"), grid_plot, preset_select, kernel_input,
               kernel_sum_div, status, width=CONTROL_WIDTH + 20),
        column(section_label("Pictures"),
               row(original_plot, filtered_plot, sizing_mode="stretch_width"),
               sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    refresh()
    actions = {"train": refresh, "refresh": refresh, "toggle": toggle_cell,
               "preset": apply_preset, "kernel": apply_kernel}
    return layout, actions
