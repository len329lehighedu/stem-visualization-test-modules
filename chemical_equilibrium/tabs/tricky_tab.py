"""Tricky cases tab: catalyst, inert gas at constant volume, and the solid case."""

from bokeh.models import Button, ColumnDataSource, DataTable, Select, Slider, TableColumn
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, status_div, ok, error
from tabs.species_lines import species_lines, show_species, time_data, fit_y_range

TAB = {"id": "tricky", "title": "Tricky cases", "order": 3}


def _fmt(value) -> str:
    """Readable table cell: floats with four significant digits."""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def tricky_tab_layout(engine, storage):
    """Build the Tricky cases tab. Returns (layout, actions)."""
    rxn_names = engine.reactions()
    # Default is the endothermic-free speed-up case: H2 + I2 with the catalyst on, so the first run
    # shows a difference between the dashed (before) and solid (after) curves.
    reaction = Select(name="tricky_reaction",
                      title="Reaction (solid case: CaCO3 ⇌ CaO + CO2)",
                      value="H2 + I2 ⇌ 2HI", options=rxn_names)
    catalyst = Select(name="tricky_catalyst", title="Catalyst", value="on", options=["off", "on"])
    inert = Slider(name="tricky_inert",
                   title="Inert gas at constant volume (mol per mol)",
                   start=0, end=2, value=0, step=0.1)
    volume = Slider(name="tricky_volume", title="Volume factor V_new / V_old (solid case)",
                    start=0.25, end=4.0, value=0.5, step=0.05)
    run_btn = Button(name="tricky_run", label="Run case", button_type="primary")
    status = status_div()

    before_src = ColumnDataSource(dict(t=[]))
    after_src = ColumnDataSource(dict(t=[]))
    # Log time axis: the catalyst's faster approach is spread across the plot instead
    # of being squeezed against the y-axis in the first seconds of a linear axis.
    p_time = figure(title="Before and after the case", x_axis_label="t (model seconds, log)",
                    x_axis_type="log", y_axis_label="concentration (mol/L)",
                    sizing_mode="stretch_width", height=360)
    before_lines, before_items = species_lines(p_time, before_src, dashed=True)
    after_lines, after_items = species_lines(p_time, after_src)

    status_src = ColumnDataSource(dict(quantity=[], before=[], after=[]))
    table = DataTable(name="tricky_status", source=status_src, columns=[
        TableColumn(field="quantity", title="quantity"),
        TableColumn(field="before", title="before (dashed)"),
        TableColumn(field="after", title="after (your settings)"),
    ], width=720, height=260)

    def run():
        try:
            res = engine.run_tricky(reaction.value, catalyst.value == "on", inert.value, volume.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        names = list(res["after"]["final"])
        show_species(before_lines, before_items, names, suffix=" (before)")
        show_species(after_lines, after_items, names)
        before_src.data = time_data(res["before"], names)
        after_src.data = time_data(res["after"], names)
        fit_y_range(p_time, after_src, names)
        status_src.data = dict(quantity=[r["quantity"] for r in res["rows"]],
                               before=[_fmt(r["before"]) for r in res["rows"]],
                               after=[_fmt(r["after"]) for r in res["rows"]])
        p_time.title.text = f"Before and after the case: {reaction.value}"
        status.text = ok("Case run.")

    run_btn.on_click(run)
    reaction.on_change("value", lambda attr, old, new: run())
    run()

    panel = control_panel(
        ("Case", [reaction, catalyst, inert, volume, run_btn]),
        ("Result", [status]),
    )
    layout = tab_layout(panel, p_time, table,
                        intro="Test the three common misconceptions: catalyst, inert gas at constant volume, and solids.")
    return layout, {"tricky_run": run, "refresh": run}
