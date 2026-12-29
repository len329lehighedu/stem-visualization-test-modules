"""Inflation tab: nominal versus real balance and the real return."""
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Slider, Button, Div
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, COLORS, section_label, status_div, ok, error
from engine import calc

TAB = {"id": "inflation", "title": "Inflation"}


def inflation_tab_layout(engine, storage):
    """Build the Inflation tab and return (layout, actions)."""
    inflation = Slider(start=0, end=20, value=4, step=0.1, title="Annual inflation (%)")
    rate = Slider(start=0, end=30, value=5, step=0.1, title="Annual interest rate (%)")
    deposit = Slider(start=0, end=1000000, value=1000, step=100, title="Deposit (currency)")
    years = Slider(start=1, end=50, value=10, step=1, title="Years")
    run = Button(label="Apply inflation", button_type="primary")
    status = status_div()
    readout = Div(text="")

    src = ColumnDataSource(data=dict(year=[], nominal=[], real=[]))

    main = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Nominal vs real balance",
                  x_axis_label="Year", y_axis_label="Value (currency)")
    main.line(x="year", y="nominal", source=src, color=COLORS[0], legend_label="nominal", line_width=2)
    main.line(x="year", y="real", source=src, color=COLORS[2], legend_label="real (purchasing power)", line_width=2)
    main.legend.location = "top_left"

    def refresh():
        """Recompute nominal and real balances and the Fisher real return."""
        try:
            P = float(deposit.value)
            n = int(years.value)
            r = float(rate.value)
            inf = float(inflation.value)
            c = calc.balance_curves(P, 0.0, r, n, "compound")
            nominal = c["lump_sum"].to_numpy()
            real = [calc.real_value(v, inf, t) for v, t in zip(nominal, c["year"])]
            src.data = dict(year=c["year"].tolist(), nominal=nominal.tolist(), real=real)
            rr = calc.real_return(r, inf) * 100.0
            readout.text = f"<p><b>Real return:</b> {rr:.2f}% per year</p>"
            status.text = ok("Inflation applied.")
        except ValueError as exc:
            status.text = error(str(exc))

    def on_change(attr, old, new):
        refresh()

    for w in (inflation, rate, deposit, years):
        w.on_change("value", on_change)
    run.on_click(refresh)

    controls = column(inflation, rate, deposit, years, run, status, width=CONTROL_WIDTH + 20)
    layout = row(controls, column(main, section_label("Real return"), readout, sizing_mode="stretch_width"),
                 sizing_mode="stretch_width")
    return layout, {"apply": refresh, "refresh": refresh}
