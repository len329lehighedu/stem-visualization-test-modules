"""Neurons tab: one heatmap per hidden neuron and the combined output map."""
from bokeh.layouts import column, gridplot
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, status_div, ok

TAB = {"title": "Neurons", "order": 2}


def neurons_tab_layout(engine, storage):
    """Show the shared run's neuron maps and output map at its current epoch."""
    status = status_div()
    out_src = ColumnDataSource(dict(image=[[[0.0]]], x=[0], y=[0], dw=[1], dh=[1]))
    contour_src = ColumnDataSource(dict(x=[], y=[]))
    out_fig = figure(title="Output map: how the neuron maps combine", x_axis_label="x1 (standardized)",
                     y_axis_label="x2 (standardized)", sizing_mode="stretch_width", height=520,
                     x_range=(-1.5, 1.5), y_range=(-1.5, 1.5))
    out_fig.image(image="image", x="x", y="y", dw="dw", dh="dh", source=out_src,
                  palette=["#2c7bb6", "#ffffbf", "#d7191c"], level="image")
    out_fig.line("x", "y", source=contour_src, line_width=1.5, color="black",
                 legend_label="decision boundary p=0.5 (colour: blue = class 0, red = class 1)")
    out_fig.legend.location = "top_right"
    # The number of neurons changes with the run, so the grid is replaced on each refresh.
    neuron_box = column(sizing_mode="stretch_width")

    def refresh():
        run = storage.get("run")
        if run is None:
            status.text = ok("No run yet. Press Train on the Train tab.")
            neuron_box.children = []
            return
        grid = engine.grid_maps(run.params)
        ax = grid["axis"]
        out_src.data = dict(image=[grid["prob"]], x=[ax[0]], y=[ax[0]],
                            dw=[ax[-1] - ax[0]], dh=[ax[-1] - ax[0]])
        contour_src.data = dict(x=grid["contour"]["x"], y=grid["contour"]["y"])
        neuron_box.children = _neuron_grid(grid, ax)
        status.text = ok(f"Showing epoch {run.epoch} with {run.config['n_hidden']} neurons. "
                         "Colour in the output map: blue is probability near 0 (class 0), "
                         "red is near 1 (class 1); yellow is about 0.5, the boundary.")

    refresh()
    layout = tab_layout(control_panel(("Shared run", [status])), out_fig, neuron_box,
                        intro="Each small map is one hidden neuron, a line-like cut of the plane. The output map shows how they combine. "
                              "Colour is the class probability p: blue near 0 (class 0), red near 1 (class 1), yellow at 0.5.")
    return layout, {"refresh": refresh}


def _neuron_grid(grid, ax):
    """One small heatmap per hidden neuron, four to a row, stretched to the width."""
    figs = []
    for j, img in enumerate(grid["neurons"]):
        f = figure(title=f"Neuron {j + 1}", height=240, sizing_mode="stretch_width",
                   x_range=(-1.5, 1.5), y_range=(-1.5, 1.5), toolbar_location=None)
        src = ColumnDataSource(dict(image=[img], x=[ax[0]], y=[ax[0]],
                                    dw=[ax[-1] - ax[0]], dh=[ax[-1] - ax[0]]))
        f.image(image="image", x="x", y="y", dw="dw", dh="dh", source=src,
                palette=["#2c7bb6", "#ffffbf", "#d7191c"], level="image")
        figs.append(f)
    rows = [figs[i:i + 4] for i in range(0, len(figs), 4)]
    return [gridplot(rows, sizing_mode="stretch_width")] if rows else []
