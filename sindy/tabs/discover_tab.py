"""Discover tab: library, threshold, fit, coefficient table and equation pair."""
from bokeh.layouts import column
from bokeh.models import Button, ColumnDataSource, DataTable, Div, NumberFormatter, Select, Slider, StringFormatter, TableColumn

from module_theme import control_panel, error, ok, status_div, tab_layout

TAB = {"id": "discover", "title": "Discover", "order": 2}

STATUS_COLOR = {"found": "#2e7d32", "missed": "#c62828", "added": "#ef8f00", "kept": "#1f4e79"}


def _latex_term_list(terms, names):
    """Render (term, state, value) rows as one display LaTeX equation per state, each on its own line."""
    lines = []
    for j, state in enumerate(names):
        parts = []
        for term, s, value in terms:
            if s != j:
                continue
            sign = "-" if value < 0 else "+"
            parts.append(f"{sign} {abs(value):.3f}\\,{term.replace(' ', '\\,')}")
        body = " ".join(parts) if parts else "0"
        lines.append(f"\\[ \\dot{{{state}}} = {body} \\]")
    return "\n".join(lines)


def discover_tab_layout(engine, storage):
    """Build the Discover tab; returns (layout, actions)."""
    degree = Slider(title="Polynomial degree", start=1, end=5, value=3, step=1)
    use_trig = Select(title="Add sin and cos", value="no", options=[("no", "No"), ("yes", "Yes")])
    smoothing = Slider(title="Smoothing window (samples)", start=5, end=101, value=15, step=2)
    threshold = Slider(title="Sparsity threshold (log scale)", start=-3, end=0, value=-1, step=0.05)
    fit_btn = Button(label="Fit SINDy", button_type="primary")
    status = status_div()

    table_src = ColumnDataSource(dict(term=[], state=[], status=[], found=[], true=[]))
    columns = [TableColumn(field="term", title="term", formatter=StringFormatter()),
               TableColumn(field="state", title="state", formatter=StringFormatter()),
               TableColumn(field="status", title="status", formatter=StringFormatter()),
               TableColumn(field="found", title="found", formatter=NumberFormatter(format="0.000")),
               TableColumn(field="true", title="true", formatter=NumberFormatter(format="0.000"))]
    table = DataTable(source=table_src, columns=columns, width=640, height=320)
    equation = Div(text="", width=640)
    truth_note = Div(text="", width=640)

    def _threshold_value():
        return 10 ** float(threshold.value)

    def _show(run):
        """Write the coefficient table and equation text from a run."""
        rows = run["rows"]
        table_src.data = dict(
            term=[r["term"] for r in rows],
            state=[str(run["data"]["names"][r["state"]]) for r in rows],
            status=[r["status"] for r in rows],
            found=[r["found"] for r in rows],
            true=[r["true"] if r["true"] is not None else float("nan") for r in rows],
        )
        terms = [(r["term"], r["state"], r["found"]) for r in rows if r["status"] != "missed"]
        equation.text = _latex_term_list(terms, run["data"]["names"])
        if run["truth_available"]:
            truth_terms = [(r["term"], r["state"], r["true"]) for r in rows if r["true"] not in (None, 0.0)]
            truth_note.text = "<p>True equation (dark reference):</p>" + _latex_term_list(
                truth_terms, run["data"]["names"])
        else:
            truth_note.text = "<p>Uploaded data: no true equation to compare with.</p>"
        status.text = ok(
            f"Train error {run['train_rmse']:.3f}, validation error {run['validation_rmse']:.3f} (relative RMSE).")

    def fit():
        """Fit on the stored data with all discover-tab settings."""
        data = storage.get("data")
        if data is None:
            status.text = error("Load data on the Data tab first.")
            return
        try:
            run = engine.fit(data, degree.value, use_trig.value == "yes", smoothing.value,
                             _threshold_value(), storage.get("train_fraction", 0.7))
        except ValueError as exc:
            status.text = error(str(exc))
            return
        storage["run"] = run
        _show(run)

    def threshold_changed(attr, old, new):
        """Re-threshold the stored fit when the slider moves."""
        run = storage.get("run")
        if run is None:
            return
        storage["run"] = engine.refit_threshold(run, _threshold_value())
        _show(storage["run"])

    def settings_changed(attr, old, new):
        status.text = ok("Settings changed: press Fit again.")

    threshold.on_change("value", threshold_changed)
    degree.on_change("value", settings_changed)
    use_trig.on_change("value", settings_changed)
    smoothing.on_change("value", settings_changed)
    fit_btn.on_click(fit)

    panel = control_panel(
        ("1 Library", [degree, use_trig]),
        ("2 Derivatives", [smoothing]),
        ("3 Fit", [threshold, fit_btn, status]),
    )
    layout = tab_layout(panel, column(table, equation, truth_note, sizing_mode="stretch_width"),
                        intro="Set the library and the threshold, then fit. The table marks found, missed and falsely added terms.")
    return layout, {"fit": fit, "refresh": lambda: threshold_changed("value", None, None)}
