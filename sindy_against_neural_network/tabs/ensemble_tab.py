"""E-SINDy tab: bootstrap ensemble of the single fit. Reads settings from the Train tab's run."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import (Button, ColumnDataSource, Div, FactorRange, Select, Slider,
                          Span, SingleIntervalTicker)
from bokeh.models.widgets import TextInput
from bokeh.plotting import figure

from engine import systems
from engine.ensemble import SIZE_MAX, SIZE_MIN
from tabs.controls_state import run_options

CONTROL_WIDTH = 360
MAIN_HEIGHT = 380
DIAG_HEIGHT = 240


def _parse_seed(text):
    """Parse a seed text box as an integer in 0..9999."""
    s = int(str(text).strip())
    if s < 0 or s > 9999:
        raise ValueError("seed must be an integer between 0 and 9999")
    return s


def ensemble_tab_layout(engine, storage):
    """Build the E-SINDy tab. Returns (layout, actions) with 'fit' and 'refresh' no-argument functions.

    The tab fits an ensemble on the same system, noise, split and library as the chosen single run.
    For uploaded base runs the stored observed trajectory is reused, so the ensemble sees the same data.
    """
    run_select = Select(title="Base run (single fit)", value="", options=[], width=CONTROL_WIDTH)
    n_members = Slider(start=SIZE_MIN, end=SIZE_MAX, value=30, step=1, title="Number of members (n_members)",
                       width=CONTROL_WIDTH)
    inclusion_threshold = Slider(start=0.3, end=0.95, value=0.6, step=0.05,
                                 title="Inclusion threshold (inclusion_threshold)", width=CONTROL_WIDTH)
    ensemble_seed = TextInput(title="Ensemble seed (ensemble_seed)", value="0", width=CONTROL_WIDTH)
    aggregation = Select(title="Aggregation (aggregation)", value="median",
                         options=[("median", "Median"), ("mean", "Mean")], width=CONTROL_WIDTH)
    fit_btn = Button(label="Fit ensemble", button_type="primary", width=CONTROL_WIDTH)
    status = Div(text="Pick a base run, set the ensemble, press Fit ensemble.", width=CONTROL_WIDTH)
    msg = Div(text="", sizing_mode="stretch_width")

    incl_src = ColumnDataSource(data=dict(term=["none"], prob=[0.0], color=["#8a94a0"]))
    inclusion_plot = figure(title="Which terms survive most resampled fits? (dashed line: inclusion threshold)",
                            height=MAIN_HEIGHT, sizing_mode="stretch_width", x_range=FactorRange("none"),
                            y_axis_label="inclusion probability", y_range=(0, 1.05))
    inclusion_plot.vbar(x="term", top="prob", width=0.7, source=incl_src, color="color")
    inclusion_plot.xaxis.major_label_orientation = 0.8
    cutoff_line = Span(location=0.6, dimension="width", line_dash="dashed", line_color="#8a94a0")
    inclusion_plot.add_layout(cutoff_line)

    spread_src = ColumnDataSource(data=dict(term=["none"], center=[0.0], lower=[0.0], upper=[0.0]))
    spread_plot = figure(title="How much does each coefficient move across members?", height=DIAG_HEIGHT,
                         sizing_mode="stretch_width", x_range=FactorRange("none"),
                         y_axis_label="coefficient")
    spread_plot.segment(x0="term", y0="lower", x1="term", y1="upper", source=spread_src,
                        line_color="#2c7fb8", line_width=2)
    spread_plot.scatter(x="term", y="center", source=spread_src, color="#d62728", size=8,
                        legend_label="median")
    spread_plot.xaxis.major_label_orientation = 0.8

    val_src = ColumnDataSource(data=dict(t=[], data1=[], pred1=[]))
    val_plot = figure(title="Ensemble forecast of held-out data (first state)", height=DIAG_HEIGHT,
                      sizing_mode="stretch_width", x_axis_label="t", y_axis_label="x1")
    val_plot.line("t", "data1", source=val_src, legend_label="x1 data", color="#ff7f0e")
    val_plot.line("t", "pred1", source=val_src, legend_label="x1 aggregated model", color="#d62728",
                  line_dash="dashed")

    def update_options():
        """Refresh base-run choices from storage (called when the tab is opened)."""
        opts = list(run_options(storage))
        run_select.options = opts if opts else [("", "no runs yet")]
        if run_select.value not in [v for v, _ in opts]:
            run_select.value = opts[0][0] if opts else ""

    def fit():
        """Fit the ensemble on the base run's settings and show results."""
        base = storage["runs"].get(run_select.value)
        if base is None:
            status.text = "<b>No base run selected.</b> Fit a model on the Train tab first."
            return
        try:
            cfg = dict(system=base["system"], noise_sd=base["noise_sd"], seed=base["seed"],
                       train_fraction=base["train_fraction"], poly_degree=base["poly_degree"],
                       split_type=base["split_type"], block_length=base["block_length"],
                       use_fourier=base["use_fourier"], threshold=base["threshold"],
                       ridge_alpha=base["ridge_alpha"], derivative_method=base["derivative_method"],
                       ensemble_mode="on", ensemble_size=int(round(float(n_members.value))),
                       inclusion_cutoff=float(inclusion_threshold.value),
                       ensemble_seed=_parse_seed(ensemble_seed.value), aggregation=aggregation.value)
            if base["source"] == "upload":
                # Uploaded runs keep their observed trajectory; reuse it so the ensemble sees the same data.
                data = dict(t=base["t_all"], observed=base["observed_all"], clean=None,
                            state_names=base["state_names"], source="upload")
            else:
                t, clean, observed = systems.generate_trajectory(base["system"], base["noise_sd"], base["seed"])
                data = dict(t=t, observed=observed, clean=clean, state_names=base["state_names"], source="built-in")
            run = engine.fit(data, cfg)
        except Exception as exc:
            status.text = "<b>Ensemble failed:</b> " + str(exc)
            return
        _show(run)
        ens = run["ensemble"]
        text = "Ensemble fitted: %d valid members out of %d." % (ens["n_valid"], ens["n_size"])
        if ens["val_status"] == "ok":
            text += " Validation RMSE of the %s model: %.3g." % (ens["aggregation"], ens["val_rmse"])
        else:
            text += " The %s model's forecast %s, so no forecast is drawn." % (
                ens["aggregation"], "timed out" if ens["val_status"] == "timeout" else "diverged")
        status.text = text

    def _show(run):
        ens = run["ensemble"]
        names = run["term_names"]
        cutoff = float(run["inclusion_cutoff"])
        cutoff_line.location = cutoff
        center = ens[ens["aggregation"] + "_coef"]
        labels, probs, colors, centers, lows, ups = [], [], [], [], [], []
        for k, s in enumerate(run["state_names"]):
            for j, nm in enumerate(names):
                if ens["inclusion"][j, k] > 0 or run["coefficients"][j, k] != 0:
                    labels.append("d%s: %s" % (s, nm))
                    p = float(ens["inclusion"][j, k])
                    probs.append(p)
                    colors.append("#2ca02c" if p >= cutoff else "#d62728")
                    centers.append(float(center[j, k]))
                    lows.append(float(ens["p05_coef"][j, k]))
                    ups.append(float(ens["p95_coef"][j, k]))
        if not labels:
            labels, probs, colors, centers, lows, ups = ["none"], [0.0], ["#8a94a0"], [0.0], [0.0], [0.0]
        inclusion_plot.x_range.factors = labels
        incl_src.data = dict(term=labels, prob=probs, color=colors)
        spread_plot.x_range.factors = labels
        spread_src.data = dict(term=labels, center=centers, lower=lows, upper=ups)
        spread_plot.legend.items[0].label = dict(value=ens["aggregation"])
        Y_va = run["observed_val"]
        pred = ens["val_pred"] if ens["val_pred"] is not None else np.full_like(Y_va, np.nan)
        val_src.data = dict(t=run["t_val"], data1=Y_va[:, 0], pred1=pred[:, 0])
        msg.text = ("<p>Green bars are robust (at or above the inclusion threshold); red bars are fragile.</p>"
                    + ("<p><b>Warning:</b> %s</p>" % ens["warning"] if ens.get("warning") else ""))

    update_options()
    fit_btn.on_click(lambda: fit())

    controls = column(run_select, n_members, inclusion_threshold, ensemble_seed, aggregation,
                      fit_btn, status, width=CONTROL_WIDTH + 20)
    layout = column(row(controls, inclusion_plot, sizing_mode="stretch_width", spacing=20),
                    row(spread_plot, val_plot, sizing_mode="stretch_width", spacing=20),
                    msg, sizing_mode="stretch_width")
    return layout, {"fit": fit, "refresh": update_options}
