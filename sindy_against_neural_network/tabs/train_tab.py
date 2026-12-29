"""Train & Validate tab: fit SINDy models, split choice, timeline, comparison, equations and run table."""
import base64
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import (Button, ColumnDataSource, DataTable, Div, FactorRange,
                          FileInput, Select, Slider, TableColumn, NumberFormatter,
                          SingleIntervalTicker, LegendItem)
from bokeh.models.widgets import TextInput
from bokeh.plotting import figure

from engine import systems
from engine.check_datafile import validate_upload, check_split_settings
from engine.splits import split_indices
from tabs.controls_state import UPLOAD_NOTE, SPLIT_OPTIONS, block_length_visible

CONTROL_WIDTH = 360
MAIN_HEIGHT = 380
DIAG_HEIGHT = 220
COLOR_X1 = "#1f77b4"
COLOR_X2 = "#ff7f0e"
COLOR_X3 = "#2ca02c"
STATE_COLORS = [COLOR_X1, COLOR_X2, COLOR_X3]
COLOR_TRAIN = "#1f77b4"
COLOR_VAL = "#ff7f0e"


def _status_div(text, ok=True):
    color = "#1b5e20" if ok else "#b71c1c"
    return Div(text='<span style="color:%s">%s</span>' % (color, text))


def _parse_seed(text):
    """Parse the seed text box as an integer in 0..9999."""
    s = int(str(text).strip())
    if s < 0 or s > 9999:
        raise ValueError("seed must be an integer between 0 and 9999")
    return s


def _sig3(x):
    """Format a number to 3 significant digits."""
    return "%.3g" % float(x)


def _latex_equations(run):
    """One display-math block per discovered equation, with subscripted variables and
    coefficients to 3 significant digits. Each block sits on its own line."""
    Xi = run["coefficients"]
    names = run["term_names"]
    blocks = []
    for k, s in enumerate(run["state_names"]):
        parts = []
        for j in np.flatnonzero(Xi[:, k]):
            c = float(Xi[j, k])
            parts.append("%+.3g\\,%s" % (c, _latex_term(names[j])))
        body = " ".join(parts) if parts else "0"
        blocks.append("<p>$$\\dot{%s} = %s$$</p>" % (_latex_var(s), body))
    return "".join(blocks)


def _latex_var(name):
    """Subscript a state name such as x1 to x_1 for LaTeX."""
    base = name.rstrip("0123456789")
    digits = name[len(base):]
    if base and digits:
        return "%s_{%s}" % (base, digits)
    return name


def _latex_term(name):
    """Convert an internal term name such as 'x1^2 x2' or 'sin(x1)' to LaTeX."""
    if name == "1":
        return "1"
    out = []
    for tok in name.split(" "):
        if "^" in tok:
            var, p = tok.split("^")
            out.append("%s^{%s}" % (_latex_var(var), p))
        else:
            out.append(_latex_var(tok))
    return " ".join(out)


def _timeline_data(run):
    """Per-row split labels for the timeline strip: one entry per row of the trajectory."""
    m = run["split_info"]["train_idx"].size + run["split_info"]["val_idx"].size
    t = run.get("t_all")
    if t is None:
        t = np.arange(m) * run["dt"]
    label = np.array(["validation"] * m, dtype=object)
    label[run["split_info"]["train_idx"]] = "train"
    return t, label


def train_tab_layout(engine, storage):
    """Build the Train & Validate layout. Returns (layout, actions) where actions maps
    'fit' and 'refresh' to no-argument functions. Callbacks are registered once per session."""
    system = Select(title="System", value="van_der_pol",
                    options=[("van_der_pol", "Van der Pol (mu = 1)"), ("pendulum", "Damped pendulum"),
                             ("lorenz", "Lorenz"), ("upload", "Uploaded CSV")], width=CONTROL_WIDTH)
    upload = FileInput(accept=".csv", width=CONTROL_WIDTH)
    split_type = Select(title="Split type", value="time", options=SPLIT_OPTIONS, width=CONTROL_WIDTH)
    block_length = Slider(start=5, end=100, value=20, step=1, title="Block length (samples)",
                          width=CONTROL_WIDTH, visible=False)
    noise = Slider(start=0.0, end=0.1, value=0.0, step=0.001, title="Noise (fraction of state std)",
                   width=CONTROL_WIDTH)
    seed = TextInput(title="Seed (0 to 9999)", value="0", width=CONTROL_WIDTH)
    train_fraction = Slider(start=0.4, end=0.9, value=0.7, step=0.01, title="Train fraction",
                            width=CONTROL_WIDTH)
    degree = Slider(start=1, end=5, value=3, step=1, title="Polynomial degree", width=CONTROL_WIDTH)
    fourier = Select(title="Fourier terms", value="off",
                     options=[("off", "Off"), ("on", "On")], width=CONTROL_WIDTH)
    threshold = Slider(start=0.01, end=1.0, value=0.1, step=0.01, title="Threshold", width=CONTROL_WIDTH)
    ridge = Slider(start=-8, end=0, value=-6, step=0.5, title="log10 ridge alpha", width=CONTROL_WIDTH)
    deriv = Select(title="Derivative method", value="central",
                   options=[("central", "Central differences"), ("savgol", "Savitzky-Golay + central")],
                   width=CONTROL_WIDTH)
    fit_btn = Button(label="Fit", button_type="primary", width=CONTROL_WIDTH)
    compare_btn = Button(label="Compare all splits", width=CONTROL_WIDTH)
    status = _status_div("Choose settings and press Fit.")
    equations = Div(text="", sizing_mode="stretch_width")
    note = Div(text="", sizing_mode="stretch_width")
    compare_note = Div(text="", sizing_mode="stretch_width")

    tl_src = ColumnDataSource(data=dict(left=[], right=[], top=[], bottom=[], color=[], label=[]))
    timeline = figure(title="Timeline: training (blue), validation (orange)",
                      height=180, sizing_mode="stretch_width", x_axis_label="t",
                      y_range=(0, 1), toolbar_location=None)
    timeline.quad(left="left", right="right", bottom="bottom", top="top", color="color", source=tl_src)
    timeline.yaxis.visible = False
    timeline.grid.visible = False

    val_src = ColumnDataSource(data=dict(t=[], data1=[], data2=[], data3=[],
                                         pred1=[], pred2=[], pred3=[]))
    val_plot = figure(title="Validation: data against discovered model", height=MAIN_HEIGHT,
                      sizing_mode="stretch_width", x_axis_label="t", y_axis_label="state value")
    val_renderers = {}
    for k in range(3):
        col = STATE_COLORS[k]
        val_renderers["data%d" % (k + 1)] = val_plot.line(
            "t", "data%d" % (k + 1), source=val_src, legend_label="x%d data" % (k + 1), color=col)
        val_renderers["pred%d" % (k + 1)] = val_plot.line(
            "t", "pred%d" % (k + 1), source=val_src, legend_label="x%d model" % (k + 1), color=col,
            line_dash="dashed")

    def _set_legend_visibility(n_states):
        """Hide renderers, and their legend entries, for variables the system does not have."""
        for k in range(3):
            visible = k < n_states
            val_renderers["data%d" % (k + 1)].visible = visible
            val_renderers["pred%d" % (k + 1)].visible = visible
        items = []
        for k in range(min(n_states, 3)):
            items.append(("x%d data" % (k + 1), [val_renderers["data%d" % (k + 1)]]))
            items.append(("x%d model" % (k + 1), [val_renderers["pred%d" % (k + 1)]]))
        val_plot.legend.items = [LegendItem(label=lab, renderers=r) for lab, r in items]

    coef_src = ColumnDataSource(data=dict(term=[], coef=[]))
    coef_plot = figure(title="Coefficients (nonzero terms)", height=DIAG_HEIGHT,
                       sizing_mode="stretch_width", x_range=FactorRange(), y_axis_label="coefficient")
    coef_plot.vbar(x="term", top="coef", width=0.7, source=coef_src, color="#2c7fb8")
    coef_plot.xaxis.major_label_orientation = 0.8

    act_src = ColumnDataSource(data=dict(eq=[], active=[]))
    act_plot = figure(title="Active terms per equation", height=DIAG_HEIGHT,
                      sizing_mode="stretch_width", x_range=FactorRange(), y_axis_label="active terms")
    act_plot.vbar(x="eq", top="active", width=0.6, source=act_src, color="#41ab5d")
    act_plot.yaxis.ticker = SingleIntervalTicker(interval=1)

    cmp_src = ColumnDataSource(data=dict(split=[], rollout=[], pointwise=[], terms=[]))
    cmp_table = DataTable(source=cmp_src, width=1050, height=160, sizing_mode="stretch_width", columns=[
        TableColumn(field="split", title="Split type", width=140),
        TableColumn(field="rollout", title="Rollout RMSE", width=120,
                    formatter=NumberFormatter(format="0.00e+0")),
        TableColumn(field="pointwise", title="Pointwise RMSE", width=120,
                    formatter=NumberFormatter(format="0.00e+0")),
        TableColumn(field="terms", title="Surviving terms", width=600),
    ])

    runs_src = ColumnDataSource(data=dict(run=[], system=[], split=[], degree=[], fourier=[], threshold=[],
                                          noise=[], seed=[], val_rmse=[], equations=[]))
    runs_table = DataTable(source=runs_src, width=1050, height=220, sizing_mode="stretch_width", columns=[
        TableColumn(field="run", title="Run"), TableColumn(field="system", title="System"),
        TableColumn(field="split", title="Split"),
        TableColumn(field="degree", title="Degree"), TableColumn(field="fourier", title="Fourier"),
        TableColumn(field="threshold", title="Threshold"), TableColumn(field="noise", title="Noise"),
        TableColumn(field="seed", title="Seed"),
        TableColumn(field="val_rmse", title="Val RMSE",
                    formatter=NumberFormatter(format="0.00e+0")),
        TableColumn(field="equations", title="Equations"),
    ])

    def _decode_upload():
        """Decode the uploaded base64 file and validate it; returns (data dict, message)."""
        try:
            value = upload.value
        except ValueError:
            value = None
        if not value:
            return None, "Choose a CSV file first."
        try:
            raw = base64.b64decode(value)
        except Exception:
            return None, "The uploaded file could not be decoded."
        df, msg = validate_upload(raw)
        if df is None:
            return None, msg
        t = df["t"].to_numpy(dtype=float)
        cols = [c for c in df.columns if c != "t"]
        Y = df[cols].to_numpy(dtype=float)
        return dict(t=t, observed=Y, clean=None, state_names=cols, source="upload"), None

    def _current_settings():
        """Read the split settings from the controls; the block length is only used for random blocks."""
        return dict(split_type=split_type.value, block_length=int(round(float(block_length.value))),
                    train_fraction=float(train_fraction.value))

    def _data_and_system():
        """Return (data, run_system, cfg_seed) from the current controls, or raise ValueError."""
        sysname = system.value
        if sysname == "upload":
            data, msg = _decode_upload()
            if data is None:
                raise ValueError(msg)
            return data, "upload", 0
        cfg_seed = _parse_seed(seed.value)
        t, clean, observed = systems.generate_trajectory(sysname, float(noise.value), cfg_seed)
        names = systems.SYSTEMS[sysname]["names"]
        data = dict(t=t, observed=observed, clean=clean, state_names=names, source="built-in")
        return data, sysname, cfg_seed

    def _config(run_system, cfg_seed, split, block):
        return dict(system=run_system, noise_sd=float(noise.value), seed=cfg_seed,
                    train_fraction=float(train_fraction.value), poly_degree=int(degree.value),
                    use_fourier=(fourier.value == "on"), threshold=float(threshold.value),
                    ridge_alpha=float(10.0 ** ridge.value), derivative_method=deriv.value,
                    split_type=split, block_length=block, ensemble_mode="off")

    def _check(data, split, block):
        """Check split settings against the data; return a message or None."""
        m = np.asarray(data["t"]).size
        n_terms = 1 + len(data["state_names"])
        ok, msg = check_split_settings([m], split, float(train_fraction.value), block, n_terms)
        return None if ok else msg

    def _refresh_table():
        """Rebuild the fitted-runs table from storage so every stored run is listed newest first."""
        cols = dict(run=[], system=[], split=[], degree=[], fourier=[], threshold=[],
                    noise=[], seed=[], val_rmse=[], equations=[])
        for rid in reversed(storage["order"]):
            run = storage["runs"].get(rid)
            if run is None:
                continue
            vr = run["val_rmse"]
            cols["run"].append(rid)
            cols["system"].append(str(run["system"]))
            cols["split"].append(str(run["split_type"]))
            cols["degree"].append(int(run["poly_degree"]))
            cols["fourier"].append("on" if run["use_fourier"] else "off")
            cols["threshold"].append(float(run["threshold"]))
            cols["noise"].append(float(run["noise_sd"]))
            cols["seed"].append(int(run["seed"]))
            cols["val_rmse"].append(float(vr) if not isinstance(vr, str) else float("nan"))
            cols["equations"].append(" | ".join(run["equations"]))
        runs_src.data = cols

    def refresh():
        """Fit the single model from the current controls; update all Train outputs."""
        try:
            data, run_system, cfg_seed = _data_and_system()
            s = _current_settings()
            bad = _check(data, s["split_type"], s["block_length"])
            if bad:
                status.text = _status_div(bad, ok=False).text
                return
            run = engine.fit(data, _config(run_system, cfg_seed, s["split_type"], s["block_length"]))
        except Exception as exc:
            status.text = _status_div("Fit failed: " + str(exc), ok=False).text
            return
        run["t_all"] = np.asarray(data["t"], dtype=float)
        # The E-SINDy tab refits on the whole trajectory; an upload cannot be generated again there.
        run["observed_all"] = np.asarray(data["observed"], dtype=float)
        storage["runs"][run["run_id"]] = run
        storage["order"].append(run["run_id"])
        del storage["order"][:-50]
        for old in [k for k in storage["runs"] if k not in storage["order"]]:
            del storage["runs"][old]
        _show_run(run)

    def compare():
        """Fit all three split types with the current seed, fraction and block length."""
        try:
            data, run_system, cfg_seed = _data_and_system()
            s = _current_settings()
            bad = _check(data, "random_block", s["block_length"])
            if bad:
                compare_note.text = _status_div(bad, ok=False).text
                return
            res = engine.compare_splits(data, _config(run_system, cfg_seed, "time", s["block_length"]))
        except Exception as exc:
            compare_note.text = _status_div("Comparison failed: " + str(exc), ok=False).text
            return
        rows = dict(split=[], rollout=[], pointwise=[], terms=[])
        for st in ("time", "random_sample", "random_block"):
            r = res["results"][st]
            rows["split"].append(st)
            rows["rollout"].append(float(r["rollout_rmse"]) if not isinstance(r["rollout_rmse"], str) else float("nan"))
            rows["pointwise"].append(float(r["pointwise_rmse"]))
            rows["terms"].append(" | ".join(r["terms"]))
        cmp_src.data = rows
        compare_note.text = (_status_div(res["message"], ok=False).text if res["message"]
                             else _status_div("The three splits agree on terms and errors.").text)

    def _show_run(run):
        equations.text = "<h3>Discovered equations</h3>" + _latex_equations(run)
        if run["val_status"] != "ok":
            status.text = _status_div("Validation rollout " + run["val_status"] +
                                      ": the discovered model did not stay finite.", ok=False).text
        else:
            status.text = _status_div("Fitted %s (%s split). Validation RMSE %s." % (
                run["run_id"], run["split_type"], _sig3(run["val_rmse"]) if not isinstance(run["val_rmse"], str) else run["val_rmse"])).text
        note.text = ("<p>%s</p>" % UPLOAD_NOTE) if run["source"] == "upload" else ""
        _update_timeline(run)
        Y_va = run["observed_val"]
        pred = run["val_pred"] if run["val_pred"] is not None else np.full_like(Y_va, np.nan)
        n_states = Y_va.shape[1]
        _set_legend_visibility(n_states)
        cols = {"t": run["t_val"]}
        n_va = Y_va.shape[0]
        for k in range(3):
            if k < n_states:
                cols["data%d" % (k + 1)] = Y_va[:, k]
                cols["pred%d" % (k + 1)] = pred[:, k]
            else:
                cols["data%d" % (k + 1)] = np.full(n_va, np.nan)
                cols["pred%d" % (k + 1)] = np.full(n_va, np.nan)
        val_src.data = cols
        Xi = run["coefficients"]
        labels, values = [], []
        for k, s in enumerate(run["state_names"]):
            for j in np.flatnonzero(Xi[:, k]):
                labels.append("d%s: %s" % (s, run["term_names"][j]))
                values.append(float(Xi[j, k]))
        coef_plot.x_range.factors = labels if labels else ["none"]
        coef_src.data = dict(term=labels if labels else ["none"], coef=values if values else [0.0])
        eqs = ["d%s" % s for s in run["state_names"]]
        act_plot.x_range.factors = eqs
        act_src.data = dict(eq=eqs, active=[int(a) for a in run["active"]])
        _refresh_table()

    def _update_timeline(run):
        """Colour each training stretch blue and each validation stretch orange, one bar per run."""
        t, label = _timeline_data(run)
        left, right, color, lab = [], [], [], []
        if t.size < 2:
            tl_src.data = dict(left=[], right=[], top=[], bottom=[], color=[], label=[])
            return
        dt = float(np.median(np.diff(t)))
        start = 0
        for i in range(1, t.size + 1):
            if i == t.size or label[i] != label[start]:
                left.append(float(t[start]))
                right.append(float(t[i - 1]) + dt)
                color.append(COLOR_TRAIN if label[start] == "train" else COLOR_VAL)
                lab.append(label[start])
                start = i
        tl_src.data = dict(left=left, right=right, color=color, label=lab,
                           top=[1] * len(left), bottom=[0] * len(left))

    def on_split_change(attr, old, new):
        block_length.visible = block_length_visible(new)

    split_type.on_change("value", on_split_change)
    fit_btn.on_click(lambda: refresh())
    compare_btn.on_click(lambda: compare())

    # The control column keeps its width and the plots take the rest of the page. It is 20 px wider than its
    # widgets, which have a margin on each side: with the same width their right edge was cut off.
    controls = column(system, upload, split_type, block_length, noise, seed, train_fraction, degree,
                      fourier, threshold, ridge, deriv, fit_btn, compare_btn, status,
                      width=CONTROL_WIDTH + 20)
    main = column(equations, note, timeline, val_plot, sizing_mode="stretch_width")
    diag = row(coef_plot, act_plot, sizing_mode="stretch_width", spacing=20)
    layout = column(row(controls, main, sizing_mode="stretch_width", spacing=20), diag,
                    Div(text="<h3>Split comparison</h3>"), compare_note, cmp_table,
                    Div(text="<h3>Fitted runs</h3>"), runs_table, sizing_mode="stretch_width")
    return layout, {"fit": refresh, "refresh": refresh, "compare": compare}
