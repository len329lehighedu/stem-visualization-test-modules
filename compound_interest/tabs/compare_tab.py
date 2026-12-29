"""Compare tab: lump sum versus monthly deposits under a fairness rule."""
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Select, Slider, Button, Div, DataTable, TableColumn, NumberFormatter
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, COLORS, section_label, status_div, ok, error
from engine import calc

TAB = {"id": "compare", "title": "Compare"}

ROW_HEIGHT = 28    # approximate pixel height of one table row
HEADER_HEIGHT = 34  # approximate pixel height of the table header
MAX_YEARS = 50      # the years slider allows at most 50 years (51 rows with year 0)


def compare_tab_layout(engine, storage):
    """Build the Compare tab and return (layout, actions)."""
    rule = Select(title="Fair comparison rule", value="equal_total_paid_in",
                  options=["equal_total_paid_in", "equal_monthly_amount"])
    monthly = Slider(start=0, end=10000, value=100, step=10, title="Monthly deposit (currency)")
    run = Button(label="Compare", button_type="primary")
    status = status_div()
    deposit = Slider(start=0, end=1000000, value=1000, step=100, title="Lump sum (currency)")
    years = Slider(start=1, end=50, value=10, step=1, title="Years")
    rate = Slider(start=0, end=30, value=5, step=0.1, title="Annual interest rate (%)")

    src_line = ColumnDataSource(data=dict(year=[], lump_sum=[], monthly=[]))
    src_table = ColumnDataSource(data=dict(year=[], lump_sum=[], monthly=[]))
    totals = Div(text="")

    main = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Lump sum vs monthly deposits",
                  x_axis_label="Year", y_axis_label="Balance (currency)")
    main.line(x="year", y="lump_sum", source=src_line, color=COLORS[0], legend_label="lump sum", line_width=2)
    main.line(x="year", y="monthly", source=src_line, color=COLORS[1], legend_label="monthly", line_width=2)
    main.legend.location = "top_left"

    fmt = NumberFormatter(format="0.00")
    # Size the table to the number of rows (year 0 through n) so the last year is always visible,
    # instead of a fixed height that cut the table off at about year 9.
    table_height = HEADER_HEIGHT + ROW_HEIGHT * (MAX_YEARS + 1)
    table = DataTable(source=src_table, height=table_height, sizing_mode="stretch_width",
                      autosize_mode="none", index_position=None, columns=[
                          TableColumn(field="year", title="Year"),
                          TableColumn(field="lump_sum", title="Lump sum balance", formatter=fmt),
                          TableColumn(field="monthly", title="Monthly balance", formatter=fmt),
                      ])

    def refresh():
        """Recompute both styles under the chosen rule and redraw."""
        try:
            P = float(deposit.value)
            n = int(years.value)
            r = float(rate.value)
            M_used, paid = calc.fair_monthly(P, n, rule.value, monthly.value)
            c = calc.balance_curves(P, M_used, r, n, "compound")
            src_line.data = dict(year=c["year"].tolist(), lump_sum=c["lump_sum"].tolist(),
                                 monthly=c["monthly"].tolist())
            tbl = calc.year_table(P, M_used, r, n)
            src_table.data = dict(year=tbl["year"].tolist(), lump_sum=tbl["lump_sum"].tolist(),
                                  monthly=tbl["monthly"].tolist())
            # Show exactly n+1 rows (years 0..n) so the table height matches the data.
            table.height = HEADER_HEIGHT + ROW_HEIGHT * (n + 1)
            totals.text = (f"<p>Monthly amount used: {M_used:.2f}. Total paid in: lump sum {P:.2f}, "
                           f"monthly {paid:.2f}.</p>")
            status.text = ok("Comparison updated.")
        except ValueError as exc:
            status.text = error(str(exc))

    def on_change(attr, old, new):
        refresh()

    rule.on_change("value", on_change)
    run.on_click(refresh)

    controls = column(rule, monthly, deposit, years, rate, run, status, width=CONTROL_WIDTH + 20)
    layout = row(controls, column(main, totals, section_label("Year by year"), table,
                                  sizing_mode="stretch_width"), sizing_mode="stretch_width")
    return layout, {"compare": refresh, "refresh": refresh}
