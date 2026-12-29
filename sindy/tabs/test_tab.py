"""Test tab: simulate the found model from new starts; training versus validation error."""
import numpy as np
from bokeh.layouts import column
from bokeh.models import (Button, ColumnDataSource, DataTable, LabelSet, NumberFormatter, Select,
                          StringFormatter, TableColumn)
from bokeh.plotting import figure

from engine import systems
from module_theme import MODEL_COLORS, COLORS, control_panel, error, ok, status_div, tab_layout

TAB = {"id": "test", "title": "Test", "order": 4}


def test_tab_layout(engine, storage):
    """Build the Test tab; returns (layout, actions)."""
    new_ic = Select(title="New starting point", value="ic_1",
                    options=[("ic_1", "Starting point 1"), ("ic_2", "Starting point 2"),
                             ("ic_3", "Starting point 3")])
    simulate = Button(label="Simulate found model", button_type="primary")
    status = status_div()

    overlay_true = ColumnDataSource(dict(x=[], y=[]))
    overlay_found = ColumnDataSource(dict(x=[], y=[]))
    bar_src = ColumnDataSource(dict(segment=["training", "validation"], value=[1e-12, 1e-12],
                                    label=["", ""], mid=[0.5, 1.5]))
    err_src = ColumnDataSource(dict(segment=[], relative_rmse=[]))

    # The real system is drawn last and dashed, so it stays visible on top of the found model.
    p_overlay = figure(title="Real system versus found model (first state)",
                       x_axis_label="time (s)", y_axis_label="state value", sizing_mode="stretch_width", height=380)
    p_overlay.line("x", "y", source=overlay_found, line_color=MODEL_COLORS[0], line_width=2.0,
                   legend_label="found model")
    p_overlay.line("x", "y", source=overlay_true, line_color=COLORS["truth"], line_dash="dashed",
                   line_width=3.0, legend_label="real system")
    p_overlay.legend.click_policy = "hide"

    p_bar = figure(title="Relative RMSE: training versus validation", x_range=["training", "validation"],
                   width=400, height=380, y_axis_label="relative RMSE")
    p_bar.vbar(x="segment", top="value", width=0.5, source=bar_src, color="#1f4e79")
    p_bar.add_layout(LabelSet(x="segment", y="value", text="label", source=bar_src,
                              text_align="center", y_offset=6, text_font_size="12px"))

    columns = [TableColumn(field="segment", title="segment", formatter=StringFormatter()),
               TableColumn(field="relative_rmse", title="relative RMSE",
                           formatter=NumberFormatter(format="0.000"))]
    errors_table = DataTable(source=err_src, columns=columns, width=400, height=120)

    def _ic_index():
        return int(new_ic.value.split("_")[1]) - 1

    def refresh():
        """Update the training and validation bars and table from the stored run."""
        run = storage.get("run")
        if run is None:
            status.text = ok("Fit a model on the Discover tab first.")
            return
        train_v, val_v = float(run["train_rmse"]), float(run["validation_rmse"])
        bar_src.data = dict(segment=["training", "validation"],
                            value=[max(train_v, 1e-12), max(val_v, 1e-12)],
                            label=[f"{train_v:.3f}", f"{val_v:.3f}"],
                            mid=[0.5, 1.5])
        err_src.data = dict(segment=["training", "validation"],
                            relative_rmse=[train_v, val_v])
        status.text = ok("Training and validation errors shown separately.")

    def simulate_run():
        """Simulate the found model from the chosen starting point."""
        run = storage.get("run")
        if run is None:
            status.text = error("No fitted model: press Fit on the Discover tab first.")
            return
        data = run["data"]
        if data["system"] == "upload":
            status.text = error("The new-start test needs a built-in system.")
            return
        spec = systems.SYSTEMS[data["system"]]
        horizon = 2.0 if data["system"] == "lorenz" else 10.0
        dt = spec["dt"]
        x0 = systems.initial_conditions(data["system"])[_ic_index()]
        t_eval = np.arange(0.0, horizon + 1e-12, dt)
        try:
            truth = engine.simulate_true_at(data["system"], x0, t_eval)
            t_sim, pred, diverged = engine.simulate(run, x0, (0.0, horizon), dt)
        except (ValueError, RuntimeError) as exc:
            status.text = error(str(exc))
            return
        n = min(len(truth), len(pred))
        overlay_true.data = dict(x=t_eval[:n].tolist(), y=truth[:n, 0].tolist())
        overlay_found.data = dict(x=t_sim[:n].tolist(), y=np.nan_to_num(pred[:n, 0]).tolist())
        storage["simulation"] = {"x0": x0.tolist(), "t": t_sim.tolist(), "states": pred.tolist(),
                                 "diverged": diverged}
        refresh()
        if diverged:
            status.text = error("The found model diverged (blow-up) from this starting point.")
        else:
            status.text = ok("Simulation complete.")

    simulate.on_click(simulate_run)
    refresh()
    panel = control_panel(("1 Starting point", [new_ic]), ("2 Run", [simulate, status]))
    layout = tab_layout(panel, column(p_overlay, sizing_mode="stretch_width"),
                        column(p_bar, errors_table, sizing_mode="stretch_width"),
                        intro="Simulate the found model from new starts and overlay the real system. Validation error sits next to training error.")
    return layout, {"simulate": simulate_run, "refresh": refresh}
