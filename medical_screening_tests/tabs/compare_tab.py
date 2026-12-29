"""Compare groups tab: the same test in a low-risk and a high-risk group."""

from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Div, FactorRange, Slider
from bokeh.plotting import figure

from engine.validate_inputs import validate_percent
from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div
from tabs.explore_tab import DIM_COLOUR, OUTCOME_COLOURS, OUTCOME_FACTORS, error, ok

TAB = {"title": "Compare groups"}
SENSITIVITY = 90
SPECIFICITY = 90


def _grid(title):
    """Return an empty dot grid figure."""
    return figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title=title, tools="", toolbar_location=None)


def _legend() -> Div:
    """A colour key for the four outcome groups, same colours as the count table."""
    names = ["true positive", "false positive", "false negative", "true negative"]
    items = "".join(
        f"<span style='margin-right:14px'><span style='display:inline-block;width:12px;height:12px;"
        f"border-radius:6px;background:{colour};margin-right:4px'></span>{name}</span>"
        for colour, name in zip(OUTCOME_COLOURS, names)
    )
    return Div(text=items, styles={"font-size": "13px", "color": "#4f5f6f", "margin": "4px 0"})


def compare_tab_layout(engine, storage):
    """Build the Compare groups tab and return (TabPanel, actions)."""
    low = Slider(start=0, end=100, step=1, value=1, title="Low-risk group prevalence (%)", width=CONTROL_WIDTH)
    high = Slider(start=0, end=100, step=1, value=30, title="High-risk group prevalence (%)", width=CONTROL_WIDTH)
    status = status_div()
    positions = engine.positions()

    low_source = ColumnDataSource(data=dict(x=positions[0], y=positions[1], colour=[DIM_COLOUR] * engine.population))
    high_source = ColumnDataSource(data=dict(x=positions[0], y=positions[1], colour=[DIM_COLOUR] * engine.population))
    low_grid = _grid("Low-risk group")
    high_grid = _grid("High-risk group")
    for fig, src in ((low_grid, low_source), (high_grid, high_source)):
        fig.scatter(x="x", y="y", size=7, color="colour", source=src, marker="circle")
        fig.xaxis.visible = False
        fig.yaxis.visible = False
        fig.grid.visible = False

    bar_source = ColumnDataSource(data=dict(group=["low-risk", "high-risk"], ppv=[0, 0]))
    bars = figure(
        height=DIAGNOSTIC_HEIGHT,
        sizing_mode="stretch_width",
        x_range=FactorRange("low-risk", "high-risk"),
        y_range=(0, 100),
        title="Positive predictive value (%)",
        tools="",
        toolbar_location=None,
    )
    bars.vbar(x="group", top="ppv", width=0.5, color="#2c7fb8", source=bar_source)
    bars.yaxis.axis_label = "positive predictive value (%)"

    def read_inputs():
        return (
            validate_percent(low.value, "low-risk prevalence"),
            validate_percent(high.value, "high-risk prevalence"),
        )

    def group_dots(counts):
        dots = engine.dots(counts)
        return [OUTCOME_COLOURS[OUTCOME_FACTORS.index(lab)] for lab in dots]

    def refresh():
        try:
            lp, hp = read_inputs()
        except ValueError as exc:
            status.text = error(str(exc))
            return
        low_counts = engine.counts(lp, SENSITIVITY, SPECIFICITY)
        high_counts = engine.counts(hp, SENSITIVITY, SPECIFICITY)
        low_source.data = dict(x=positions[0], y=positions[1], colour=group_dots(low_counts))
        high_source.data = dict(x=positions[0], y=positions[1], colour=group_dots(high_counts))
        low_ppv = engine.ppv(low_counts)
        high_ppv = engine.ppv(high_counts)
        bar_source.data = dict(group=["low-risk", "high-risk"], ppv=[low_ppv or 0, high_ppv or 0])
        status.text = ok(
            f"Same test (sensitivity {SENSITIVITY}%, specificity {SPECIFICITY}%): low-risk PPV {low_ppv if low_ppv is not None else 'undefined'}%, high-risk PPV {high_ppv if high_ppv is not None else 'undefined'}%."
        )

    def on_slider(attr, old, new):
        refresh()

    low.on_change("value", on_slider)
    high.on_change("value", on_slider)

    controls = column(
        section_label("Two groups, one test"),
        low,
        high,
        status,
        width=CONTROL_WIDTH + 20,
    )
    main = column(
        _legend(),
        row(low_grid, high_grid, sizing_mode="stretch_width"),
        bars,
        sizing_mode="stretch_width",
    )
    layout = row(controls, main, sizing_mode="stretch_width")
    refresh()
    actions = {"refresh": refresh}
    return layout, actions
