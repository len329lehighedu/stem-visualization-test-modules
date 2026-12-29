"""Compare reactions tab: the same volume change applied to every reaction."""

from bokeh.layouts import column
from bokeh.models import Button, ColumnDataSource, DataTable, Select, Slider, TableColumn
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, status_div, ok, error
from tabs.species_lines import species_lines, show_species, time_data, fit_y_range

TAB = {"id": "compare", "title": "Compare reactions", "order": 2}


def compare_tab_layout(engine, storage):
    """Build the Compare tab. Returns (layout, actions)."""
    rxn_names = engine.reactions()
    reaction = Select(name="compare_reaction", title="Reaction to compare",
                      value=rxn_names[0], options=rxn_names)
    volume = Slider(name="compare_volume", title="Volume factor V_new / V_old",
                    start=0.25, end=4.0, value=0.5, step=0.05)
    apply_btn = Button(name="compare_apply", label="Apply volume change", button_type="primary")
    status = status_div()

    time_src = ColumnDataSource(dict(t=[]))
    # Pre-change equilibrium as dashed reference lines, labelled "before change".
    before_src = ColumnDataSource(dict(t=[]))
    p_time = figure(title="Compression or expansion", x_axis_label="t (model seconds)",
                    y_axis_label="concentration (mol/L)", sizing_mode="stretch_width", height=360)
    before_lines, before_items = species_lines(p_time, before_src, dashed=True)
    lines, items = species_lines(p_time, time_src)

    table_src = ColumnDataSource(dict(reaction=rxn_names, shift=[""] * len(rxn_names)))
    table = DataTable(source=table_src, columns=[
        TableColumn(field="reaction", title="reaction"),
        TableColumn(field="shift", title="shift under this volume change"),
    ], width=720, height=200)

    def refresh():
        try:
            res = engine.run_compare(reaction.value, volume.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        sim = res["simulation"]
        names = list(sim["final"])
        base = res["base"]["conc"]  # engine returns the equilibrium record; the concentrations are under "conc"
        show_species(lines, items, names)
        show_species(before_lines, before_items, names, suffix=" (before change)")
        time_src.data = time_data(sim, names)
        # Flat reference at the pre-change equilibrium, spanning the whole run.
        end = float(sim["t"][-1])
        before_src.data = {"t": [0.0, end], **{sp: [float(base[sp])] * 2 for sp in names}}
        fit_y_range(p_time, time_src, names)
        table_src.data = dict(reaction=[r["reaction"] for r in res["rows"]],
                              shift=[r["direction"] for r in res["rows"]])
        p_time.title.text = f"Compression or expansion: {reaction.value}"
        status.text = ok("Volume change applied.")

    apply_btn.on_click(refresh)
    reaction.on_change("value", lambda attr, old, new: refresh())
    volume.on_change("value", lambda attr, old, new: refresh())
    refresh()

    panel = control_panel(
        ("Reaction", [reaction]),
        ("Stress", [volume, apply_btn]),
        ("Result", [status]),
    )
    layout = tab_layout(panel, column(p_time, table, sizing_mode="stretch_width"),
                        intro="Apply the same volume change to reactions with unequal and equal gas moles.")
    return layout, {"compare_apply": refresh, "refresh": refresh}
