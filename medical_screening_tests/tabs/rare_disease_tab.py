"""Rare disease tab: raise specificity and see the false alarms that remain."""

from bokeh.layouts import column, row
from bokeh.models import (
    ColumnDataSource,
    DataTable,
    Div,
    NumberFormatter,
    Slider,
    StringFormatter,
    TableColumn,
)
from bokeh.plotting import figure

from engine.validate_inputs import validate_percent
from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, section_label, status_div
from tabs.explore_tab import DIM_COLOUR, OUTCOME_COLOURS, OUTCOME_FACTORS, error, ok

TAB = {"title": "Rare disease"}


def _legend() -> Div:
    """A colour key for the four outcome groups, same colours as the count table."""
    names = ["true positive", "false positive", "false negative", "true negative"]
    items = "".join(
        f"<span style='margin-right:14px'><span style='display:inline-block;width:12px;height:12px;"
        f"border-radius:6px;background:{colour};margin-right:4px'></span>{name}</span>"
        for colour, name in zip(OUTCOME_COLOURS, names)
    )
    return Div(text=items, styles={"font-size": "13px", "color": "#4f5f6f", "margin": "4px 0"})


def rare_disease_tab_layout(engine, storage):
    """Build the Rare disease tab and return (TabPanel, actions)."""
    spec = Slider(start=0, end=100, step=1, value=95, title="Specificity (%)", width=CONTROL_WIDTH)
    prev = Slider(start=0, end=100, step=1, value=1, title="How common the disease is (prevalence, %)", width=CONTROL_WIDTH)
    sens = Slider(start=0, end=100, step=1, value=95, title="Sensitivity (%)", width=CONTROL_WIDTH)
    ppv_box = Div(width=CONTROL_WIDTH, text="")
    status = status_div()

    positions = engine.positions()
    grid_source = ColumnDataSource(data=dict(x=positions[0], y=positions[1], colour=[DIM_COLOUR] * engine.population))
    grid = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="1000 people, one dot each", tools="", toolbar_location=None)
    grid.scatter(x="x", y="y", size=9, color="colour", source=grid_source, marker="circle")
    grid.xaxis.visible = False
    grid.yaxis.visible = False
    grid.grid.visible = False

    count_source = ColumnDataSource(data=dict(group=["true positive", "false positive"], count=[0, 0]))
    table = DataTable(
        source=count_source,
        columns=[
            TableColumn(field="group", title="Group", formatter=StringFormatter()),
            TableColumn(field="count", title="People", formatter=NumberFormatter(format="0")),
        ],
        height=120,
        sizing_mode="stretch_width",
        index_position=None,
    )

    def read_inputs():
        return (
            validate_percent(prev.value, "prevalence"),
            validate_percent(sens.value, "sensitivity"),
            validate_percent(spec.value, "specificity"),
        )

    def refresh():
        try:
            p, s, sp = read_inputs()
        except ValueError as exc:
            status.text = error(str(exc))
            return
        counts = engine.counts(p, s, sp)
        dots = engine.dots(counts)
        colours = [OUTCOME_COLOURS[OUTCOME_FACTORS.index(lab)] for lab in dots]
        grid_source.data = dict(x=positions[0], y=positions[1], colour=colours)
        count_source.data = dict(
            group=["true positive", "false positive"],
            count=[counts["tp"], counts["fp"]],
        )
        ppv = engine.ppv(counts)
        if ppv is None:
            ppv_box.text = "No one tests positive with these settings, so the positive predictive value is undefined."
        else:
            ppv_box.text = f"<b>{ppv}%</b> of positive results are true disease. Most positives are {'false alarms' if ppv < 50 else 'true cases'}."
        status.text = ok("Rare-disease view updated.")

    def on_slider(attr, old, new):
        refresh()

    spec.on_change("value", on_slider)
    prev.on_change("value", on_slider)
    sens.on_change("value", on_slider)

    controls = column(
        section_label("Keep the disease rare"),
        prev,
        sens,
        spec,
        section_label("Positive predictive value"),
        ppv_box,
        status,
        width=CONTROL_WIDTH + 20,
    )
    main = column(
        _legend(),
        grid,
        section_label("True and false positives"),
        table,
        sizing_mode="stretch_width",
    )
    layout = row(controls, main, sizing_mode="stretch_width")
    refresh()
    actions = {"refresh": refresh}
    return layout, actions
