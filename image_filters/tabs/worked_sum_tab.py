"""Worked sum tab: nine products for one output pixel, stepped raster fill."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Slider, Button, Div
from bokeh.plotting import figure

from engine.convolution import correlate3x3, worked_sum, step_mask
from engine.presets import preset_kernel, starting_picture, DEFAULT_PRESET
from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok

TAB = {"title": "Worked sum", "order": 20}


def _state(storage):
    """Shared per-session state; falls back to the default picture and kernel."""
    base = storage.setdefault("filter", {
        "picture": starting_picture(),
        "kernel": preset_kernel(DEFAULT_PRESET),
        "border": "zero",
        "scaling": "clip",
    })
    base.setdefault("pick", (8, 8))
    base.setdefault("step", 256)
    return base


def _image_source(values):
    return {"image": [values], "x": [0], "y": [0], "dw": [16], "dh": [16]}


def _figure(title, height, x_label="column", y_label="row"):
    p = figure(title=title, sizing_mode="stretch_width", height=height, x_range=(-0.5, 15.5),
               y_range=(15.5, -0.5), toolbar_location=None)
    p.xaxis.axis_label = x_label
    p.yaxis.axis_label = y_label
    return p


def worked_sum_tab_layout(engine, storage):
    """Return (layout, actions) for the Worked sum tab."""
    state = _state(storage)
    window_source = ColumnDataSource(data=_image_source(np.zeros((16, 16))))
    stepped_source = ColumnDataSource(data=_image_source(np.zeros((16, 16))))
    products_source = ColumnDataSource(data={"term": [], "product": []})
    window_plot = _figure("Input with highlighted window", MAIN_HEIGHT)
    stepped_plot = _figure("Output so far", DIAGNOSTIC_HEIGHT, "column", "row")
    stepped_plot.image(image="image", x="x", y="y", dw="dw", dh="dh", source=stepped_source,
                       palette="Greys256")
    products_plot = figure(title="Nine products", sizing_mode="stretch_width", height=DIAGNOSTIC_HEIGHT,
                           x_range=[], toolbar_location=None)
    products_plot.xaxis.axis_label = "weight times pixel"
    products_plot.yaxis.axis_label = "product"
    products_plot.vbar(x="term", top="product", width=0.6, source=products_source)
    sum_div = Div(text="", width=CONTROL_WIDTH)
    status = status_div()

    step_slider = Slider(start=0, end=256, value=state["step"], step=1,
                         title="Output cells filled (raster order)", width=CONTROL_WIDTH)
    pick_button = Button(label="Click an output pixel", width=CONTROL_WIDTH)
    row_slider = Slider(start=0, end=15, value=state["pick"][0], step=1,
                        title="Output row", width=CONTROL_WIDTH)
    col_slider = Slider(start=0, end=15, value=state["pick"][1], step=1,
                        title="Output column", width=CONTROL_WIDTH)

    def refresh():
        pic = state["picture"]
        kernel = state["kernel"]
        border = state["border"]
        r, c = state["pick"]
        raw = correlate3x3(pic, kernel, border)
        # Filled output so far: the first `step` raster cells show the scaled
        # output, the rest stay black. At step 256 the full output is shown.
        mask = step_mask(state["step"])
        filled = np.nan_to_num(np.clip(raw, 0, 255), nan=0.0)
        stepped = np.where(mask, filled, 0.0)
        stepped_source.data = _image_source(stepped)
        window_plot.renderers = []
        window_source.data = _image_source(np.array(pic, dtype=np.float64))
        window_plot.image(image="image", x="x", y="y", dw="dw", dh="dh", source=window_source,
                          palette="Greys256")
        window_plot.rect(x=[c], y=[r], width=3, height=3, fill_alpha=0,
                         line_color="red", line_width=2)
        patch, products, total = worked_sum(pic, kernel, border, r, c)
        labels = [f"w{i + 1}{j + 1}" for i in range(3) for j in range(3)]
        products_source.data = {"term": labels, "product": products.ravel().tolist()}
        products_plot.x_range.factors = labels
        sum_div.text = (f"<b>Sum = {total:g}</b> at output ({r},{c}); "
                        f"filtered value = {raw[r, c]:g}.")

    def on_step(attr, old, new):
        state["step"] = int(new)
        refresh()

    def pick_pixel():
        state["pick"] = (int(row_slider.value), int(col_slider.value))
        status.text = ok(f"Output cell {state['pick']} selected.")
        refresh()

    step_slider.on_change("value", on_step)
    row_slider.on_change("value", lambda attr, old, new: pick_pixel())
    col_slider.on_change("value", lambda attr, old, new: pick_pixel())
    pick_button.on_click(pick_pixel)

    layout = row(
        column(section_label("Controls"), step_slider, row_slider, col_slider,
               pick_button, sum_div, status, width=CONTROL_WIDTH + 20),
        column(section_label("Input window"), window_plot,
               row(products_plot, stepped_plot, sizing_mode="stretch_width"), sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    refresh()
    actions = {"train": refresh, "refresh": refresh, "pick": pick_pixel, "step": on_step}
    return layout, actions
