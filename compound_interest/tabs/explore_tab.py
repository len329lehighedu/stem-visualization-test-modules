"""Explore tab: balance over time, split and start-early comparison."""
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Select, Slider, Button, Div, FactorRange
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, COLORS, section_label, status_div, ok, error

TAB = {"id": "explore", "title": "Explore"}


def explore_tab_layout(engine, storage):
    """Build the Explore tab and return (layout, actions)."""
    deposit = Slider(start=0, end=1000000, value=1000, step=100, title="Deposit (currency)")
    rate = Slider(start=0, end=30, value=5, step=0.1, title="Annual interest rate (%)")
    years = Slider(start=1, end=50, value=10, step=1, title="Years")
    kind = Select(title="Interest type", value="compound", options=["compound", "simple"])
    run = Button(label="Recalculate", button_type="primary")
    status = status_div()
    intro = Div(text="<p>Enter a deposit, an interest rate and a number of years, then watch the balance grow.</p>")

    src_curve = ColumnDataSource(data=dict(year=[], deposits=[], interest=[], base=[], balance=[]))
    src_split = ColumnDataSource(data=dict(component=["deposits", "interest"], amount=[0.0, 0.0]))
    src_start = ColumnDataSource(data=dict(year=[], start_year_0=[], start_late=[]))

    main = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Balance over time",
                  x_axis_label="Year", y_axis_label="Balance (currency)")
    main.varea(x="year", y1="base", y2="deposits", source=src_curve, color=COLORS[0], alpha=0.5, legend_label="deposits")
    main.varea(x="year", y1="deposits", y2="balance", source=src_curve, color=COLORS[1], alpha=0.5, legend_label="interest")
    main.legend.location = "top_left"

    split = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width", title="Final balance split",
                   x_range=FactorRange("deposits", "interest"), y_axis_label="Amount (currency)")
    split.vbar(x="component", top="amount", width=0.6, source=src_split, color=COLORS[0])

    start = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width", title="Start early vs late",
                   x_axis_label="Year", y_axis_label="Balance (currency)")
    start.line(x="year", y="start_year_0", source=src_start, color=COLORS[0], legend_label="start at year 0")
    start.line(x="year", y="start_late", source=src_start, color=COLORS[2], legend_label="start late")
    start.legend.location = "top_left"

    def refresh():
        """Recalculate the scenario and redraw all three plots."""
        try:
            params = dict(deposit=deposit.value, annual_rate=rate.value, years=int(years.value),
                          interest_type=kind.value)
            result = engine.run_scenario(params)
            c = result["curves"]
            src_curve.data = dict(year=c["year"].tolist(), deposits=c["deposits_lump"].tolist(),
                                  interest=c["interest_lump"].tolist(),
                                  base=[0.0] * len(c), balance=c["lump_sum"].tolist())
            dep, intr = result["split"]
            src_split.data = dict(component=["deposits", "interest"], amount=[dep, intr])
            early, late = result["early_late"]
            src_start.data = dict(year=c["year"].tolist(), start_year_0=early.tolist(), start_late=late.tolist())
            main.title.text = f"Balance over time ({kind.value} interest)"
            status.text = ok("Calculated.")
        except ValueError as exc:
            src_curve.data = dict(year=[], deposits=[], interest=[], base=[], balance=[])
            status.text = error(str(exc))

    def on_change(attr, old, new):
        refresh()

    for w in (deposit, rate, years, kind):
        w.on_change("value", on_change)
    run.on_click(refresh)

    controls = column(intro, deposit, rate, years, kind, run, status, width=CONTROL_WIDTH + 20)
    layout = row(controls, column(main, section_label("Diagnostics"), row(split, start, sizing_mode="stretch_width"),
                                  sizing_mode="stretch_width"), sizing_mode="stretch_width")
    return layout, {"run": refresh, "refresh": refresh}
