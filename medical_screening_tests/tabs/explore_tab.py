"""Explore tab: three sliders, the 1000-dot grid, the count table and PPV."""

from bokeh.layouts import column, row
from bokeh.models import (
    ColumnDataSource,
    DataTable,
    Div,
    NumberFormatter,
    Select,
    Slider,
    StringFormatter,
    TableColumn,
)
from bokeh.plotting import figure

from engine.validate_inputs import validate_percent
from module_theme import CONTROL_WIDTH, COLORS, MAIN_HEIGHT, section_label, status_div

TAB = {"title": "Explore"}

OUTCOME_FACTORS = ["TP", "FP", "FN", "TN"]
OUTCOME_COLOURS = ["#c0392b", "#e67e22", "#2980b9", "#27ae60"]
DIM_COLOUR = "#d0d0d0"
EXAMPLE_OPTIONS = [
    "custom",
    "rare cancer screening",
    "common infection test",
    "rare-disease challenge",
]
HIGHLIGHT_OPTIONS = ["all outcomes", "positives only"]


def _legend() -> Div:
    """A colour key for the four outcome groups, same colours as the count table."""
    names = ["true positive", "false positive", "false negative", "true negative"]
    items = "".join(
        f"<span style='margin-right:14px'><span style='display:inline-block;width:12px;height:12px;"
        f"border-radius:6px;background:{colour};margin-right:4px'></span>{name}</span>"
        for colour, name in zip(OUTCOME_COLOURS, names)
    )
    return Div(text=items, styles={"font-size": "13px", "color": "#4f5f6f", "margin": "4px 0"})


def explore_tab_layout(engine, storage):
    """Build the Explore tab and return (TabPanel, actions)."""
    prev = Slider(start=0, end=100, step=1, value=10, title="How common the disease is (prevalence, %)", width=CONTROL_WIDTH)
    sens = Slider(start=0, end=100, step=1, value=90, title="Sensitivity: diseased people who test positive (%)", width=CONTROL_WIDTH)
    spec = Slider(start=0, end=100, step=1, value=90, title="Specificity: healthy people who test negative (%)", width=CONTROL_WIDTH)
    example = Select(title="Load an example screening", value="custom", options=EXAMPLE_OPTIONS, width=CONTROL_WIDTH)
    highlight = Select(title="Highlight", value="all outcomes", options=HIGHLIGHT_OPTIONS, width=CONTROL_WIDTH)
    ppv_box = Div(width=CONTROL_WIDTH, text="")
    status = status_div()

    positions = engine.positions()
    dot_source = ColumnDataSource(data=dict(x=positions[0], y=positions[1], label=["TN"] * engine.population, colour=[DIM_COLOUR] * engine.population, alpha=[1.0] * engine.population))
    grid = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="1000 people, one dot each", tools="", toolbar_location=None)
    grid.scatter(x="x", y="y", size=9, color="colour", alpha="alpha", source=dot_source, marker="circle")
    grid.xaxis.visible = False
    grid.yaxis.visible = False
    grid.grid.visible = False

    count_source = ColumnDataSource(data=dict(group=["true positive", "false positive", "false negative", "true negative"], count=[0, 0, 0, 0]))
    table = DataTable(
        source=count_source,
        columns=[
            TableColumn(field="group", title="Group", formatter=StringFormatter()),
            TableColumn(field="count", title="People", formatter=NumberFormatter(format="0")),
        ],
        height=200,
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
        if highlight.value == "positives only":
            alpha = [1.0 if lab in ("TP", "FP") else 0.15 for lab in dots]
        else:
            alpha = [1.0] * len(dots)
        colours = [OUTCOME_COLOURS[OUTCOME_FACTORS.index(lab)] for lab in dots]
        dot_source.data = dict(x=positions[0], y=positions[1], label=list(dots), colour=colours, alpha=alpha)
        count_source.data = dict(
            group=["true positive", "false positive", "false negative", "true negative"],
            count=[counts["tp"], counts["fp"], counts["fn"], counts["tn"]],
        )
        ppv = engine.ppv(counts)
        if ppv is None:
            ppv_box.text = "No one tests positive with these settings, so the chance of disease after a positive result is undefined."
        else:
            ppv_box.text = f"<b>{ppv}%</b> of positive results are true disease ({counts['tp']} true positives out of {counts['tp'] + counts['fp']} positive results)."
        status.text = ok("Counts updated.")

    def apply_example():
        triple = engine.preset(example.value)
        if triple is None:
            status.text = ok("Custom settings: move the sliders.")
            return
        p, s, sp = triple
        # Each value goes to the slider with the same meaning: prevalence, sensitivity, specificity.
        prev.value = p
        sens.value = s
        spec.value = sp
        status.text = ok(f"Loaded example: {example.value}. Illustrative only, not clinical guidance.")

    def on_slider(attr, old, new):
        refresh()

    def on_example(attr, old, new):
        apply_example()

    def on_highlight(attr, old, new):
        refresh()

    prev.on_change("value", on_slider)
    sens.on_change("value", on_slider)
    spec.on_change("value", on_slider)
    example.on_change("value", on_example)
    highlight.on_change("value", on_highlight)

    controls = column(
        section_label("Set the test and the disease"),
        prev,
        sens,
        spec,
        example,
        highlight,
        section_label("Positive predictive value"),
        ppv_box,
        status,
        width=CONTROL_WIDTH + 20,
    )
    main = column(
        _legend(),
        grid,
        section_label("Count table"),
        table,
        sizing_mode="stretch_width",
    )
    layout = row(controls, main, sizing_mode="stretch_width")
    refresh()
    actions = {"refresh": refresh}
    return layout, actions


def error(text):
    """Return an error message as HTML."""
    from module_theme import error as theme_error

    return theme_error(text)


def ok(text):
    """Return a success message as HTML."""
    from module_theme import ok as theme_ok

    return theme_ok(text)
