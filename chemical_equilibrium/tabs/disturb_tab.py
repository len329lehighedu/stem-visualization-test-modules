"""Disturb tab: stress one equilibrium, predict, then reveal."""

from bokeh.layouts import column
from bokeh.models import Button, ColumnDataSource, Select, Slider
from bokeh.plotting import figure
from bokeh.models import Range1d

from module_theme import (control_panel, tab_layout, status_div, ok, error, facts,
                          facts_table, COLORS)
from engine import reactions
from tabs.species_lines import (species_lines, show_species, time_data, settle_data,
                                fit_y_range)

TAB = {"id": "disturb", "title": "Disturb", "order": 1}

BAR_LABELS = ["Q (current)", "K (equilibrium)"]
BAR_COLORS = ["#4b8bbe", "#999999"]
OUTCOME = {"right": "shifts right", "left": "shifts left", "none": "does not shift"}


def disturb_tab_layout(engine, storage):
    """Build the Disturb tab. Returns (layout, actions)."""
    rxn_names = engine.reactions()
    first = reactions.get_reaction(rxn_names[0])
    reaction = Select(name="reaction", title="Reaction", value=rxn_names[0], options=rxn_names)
    predict = Select(name="predict", title="Predict the shift: left, right or none",
                     value="none chosen", options=["none chosen", "left", "right", "none"])
    reveal = Button(name="reveal", label="Reveal the result", button_type="success")
    stressed = Select(name="stressed_species", title="Species to change", value="", options=[""])
    # Starts at +50 % so the app opens on a real disturbance; reset returns to 0 % (equilibrium).
    species_change = Slider(name="species_change", title="Change in species concentration (%)",
                            start=-100, end=200, value=50, step=10)
    temperature = Slider(name="temperature_k", title="Temperature (K)",
                         start=first["T_ref"] - 100, end=first["T_ref"] + 200,
                         value=first["T_ref"], step=10)
    volume = Slider(name="volume_factor", title="Volume factor V_new / V_old",
                    start=0.25, end=4.0, value=1.0, step=0.05)
    catalyst = Select(name="catalyst", title="Catalyst", value="off", options=["off", "on"])
    inert = Slider(name="inert_gas_mol_fraction",
                   title="Inert gas at constant volume (mol per mol)",
                   start=0, end=2, value=0, step=0.1)
    apply_btn = Button(name="apply", label="Apply stress", button_type="primary")
    reset_btn = Button(name="reset", label="Reset to equilibrium")
    status = status_div()

    # The indicator holds the shift, the reason and, after a reveal, the prediction check.
    shown: dict = {}
    shift_table = facts_table({"shift": "", "reason": ""})
    shift_table.name = "shift_indicator"
    state = {"last_valid": None}

    time_src = ColumnDataSource(dict(t=[]))
    settle_src = ColumnDataSource(dict(t=[]))
    p_time = figure(title="Concentrations after the stress", x_axis_label="t (model seconds)",
                    y_axis_label="concentration (mol/L)", sizing_mode="stretch_width", height=360)
    lines, items = species_lines(p_time, time_src)
    settle_lines, settle_items = species_lines(p_time, settle_src, dashed=True)

    bar_src = ColumnDataSource(dict(x=BAR_LABELS, top=[0.0, 0.0], color=BAR_COLORS))
    p_bar = figure(title="Q versus K", x_range=BAR_LABELS, y_axis_label="value",
                   width=360, height=300)
    p_bar.vbar(x="x", top="top", width=0.5, source=bar_src, color="color")

    k_src = ColumnDataSource(dict(T=[], K=[]))
    marker_src = ColumnDataSource(dict(T=[], K=[]))
    p_k = figure(title="K versus temperature", x_axis_label="temperature (K)",
                 y_axis_label="K (mol/L, log)", y_axis_type="log",
                 sizing_mode="stretch_width", height=300)
    p_k.line("T", "K", source=k_src, line_dash="dashed", color=COLORS["truth"])
    p_k.scatter("T", "K", source=marker_src, size=10, color=COLORS["accent"])

    def set_species_options():
        """The species of the chosen reaction; the temperature range follows its T_ref."""
        rec = reactions.get_reaction(reaction.value)
        opts = list(rec["nu"].keys())
        stressed.options = opts
        stressed.value = opts[-1]
        temperature.start, temperature.end = rec["T_ref"] - 100, rec["T_ref"] + 200
        temperature.value = rec["T_ref"]

    def read_controls() -> dict:
        return dict(reaction=reaction.value, species_change_pct=species_change.value,
                    stressed_species=stressed.value, temperature_k=temperature.value,
                    volume_factor=volume.value, inert_gas_mol_fraction=inert.value,
                    catalyst=catalyst.value == "on")

    def draw_k():
        """The K curve of the chosen reaction, with a marker at the chosen temperature."""
        kc = engine.k_curve(reaction.value, temperature.value)
        k_src.data = dict(T=kc["T"], K=kc["K"])
        marker_src.data = dict(T=[kc["current_T"]], K=[kc["current_K"]])
        p_k.title.text = f"K versus temperature: {reaction.value}"

    def refresh():
        """Settings moved: redraw the K curve only; the stress waits for Apply."""
        try:
            draw_k()
            status.text = ok("Settings changed: press Apply stress to see the result.")
        except ValueError as exc:
            status.text = error(str(exc))

    def apply():
        """Run the stress and draw the time course, the Q-versus-K bar and the indicator."""
        try:
            res = engine.run_disturb(**read_controls())
        except ValueError as exc:
            status.text = error(f"{exc} Showing the last valid state.")
            return
        sim = res["simulation"]
        names = list(sim["final"])
        show_species(lines, items, names)
        show_species(settle_lines, settle_items, names, suffix=" (settled)")
        time_src.data = time_data(sim, names)
        settle_src.data = settle_data(sim, names)
        fit_y_range(p_time, time_src, names)
        p_time.title.text = f"Concentrations after the stress: {reaction.value}"
        top = max([res["Q"], res["K"]] + [max(sim[f"c_{sp}"]) for sp in names])
        p_bar.y_range = Range1d(0, top * 1.2 if top > 0 else 1.0)
        bar_src.data = dict(x=BAR_LABELS, top=[res["Q"], res["K"]], color=BAR_COLORS)
        draw_k()
        shown.clear()
        shown.update({"shift": res["shift_text"], "reason": res["sentence"]})
        shift_table.source.data = facts(shown)
        state["last_valid"] = res
        status.text = ok("Stress applied.")

    def reveal_result():
        """Compare the learner's prediction with the shift; say so in the indicator.

        With no choice, ask for one first. With a choice, say whether it matched
        the shift and state the direction the system actually moved.
        """
        if predict.value == "none chosen":
            message = "Choose left, right or none before you reveal."
        elif state["last_valid"] is None:
            message = "Apply a stress first, then reveal."
        else:
            direction = state["last_valid"]["direction"]
            verdict = "matched" if predict.value == direction else "did not match"
            message = f"Your prediction {verdict}: the system {OUTCOME[direction]}."
        shown["prediction"] = message
        shift_table.source.data = facts(shown)

    def reset():
        species_change.value = 0
        volume.value = 1.0
        inert.value = 0
        catalyst.value = "off"
        set_species_options()
        state["last_valid"] = None
        shown.clear()
        shift_table.source.data = facts({})
        show_species(lines, items, [])
        show_species(settle_lines, settle_items, [])
        refresh()

    def change_reaction():
        set_species_options()
        apply()

    reaction.on_change("value", lambda attr, old, new: change_reaction())
    for control in (species_change, temperature, volume):
        control.on_change("value", lambda attr, old, new: refresh())
    catalyst.on_change("value", lambda attr, old, new: refresh())
    inert.on_change("value", lambda attr, old, new: refresh())
    apply_btn.on_click(apply)
    reset_btn.on_click(reset)
    reveal.on_click(reveal_result)
    set_species_options()
    apply()

    panel = control_panel(
        ("Reaction", [reaction]),
        ("Predict", [predict, reveal]),
        ("Stress", [stressed, species_change, temperature, volume, catalyst, inert,
                    apply_btn, reset_btn]),
        ("Result", [status]),
    )
    main = column(p_time, p_k, sizing_mode="stretch_width")
    layout = tab_layout(panel, main, p_bar, shift_table,
                        intro="A reaction sits at equilibrium. Apply one stress and watch the system move. "
                              "Predict first, then reveal.")
    actions = {"apply": apply, "reveal": reveal_result, "reset": reset, "refresh": refresh}
    return layout, actions
