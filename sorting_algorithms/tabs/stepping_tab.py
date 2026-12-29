"""Stepping tab: type or pick a list, guess, then step both sorts side by side."""

from bokeh.layouts import column, row
from bokeh.models import (Button, ColumnDataSource, Div, FactorRange,
                          Select, Slider, TextInput)
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, COLORS, section_label, status_div, ok, error
from engine.inputs import PRESETS
from engine.storage_keys import STEPPING_RUN, STEPPING_INDEX

TAB = {"title": "Stepping"}

BASE = "#9aa5b1"
COMPARED = "#f2c94c"
SWAPPED = "#eb5757"
PIVOT = "#2d9cdb"
DEFAULT_INPUT = "5, 2, 9, 1, 7, 3"


def _bubble_colours(record, n):
    """Colour each bar: base, compared (yellow), swapped (red)."""
    colours = [BASE] * n
    pair = record.get("pair")
    if pair is not None:
        for idx in pair:
            colours[idx] = SWAPPED if record["swapped"] else COMPARED
    return colours


def _quick_colours(record, n):
    """Colour each bar: base, compared (yellow), swapped (red), pivot (blue)."""
    colours = [BASE] * n
    pair = record.get("pair")
    if pair is not None:
        for idx in pair:
            colours[idx] = SWAPPED if record["swapped"] else COMPARED
    if record.get("pivot") is not None:
        colours[record["pivot"]] = PIVOT
    return colours


def _sub_list_band(record, n):
    """Return (left, right) of the current sub-list band, or (0, 0) when none."""
    bounds = record.get("bounds")
    if bounds is None:
        return 0, 0
    return bounds[0] - 0.5, bounds[1] + 0.5


def stepping_tab_layout(engine, storage):
    """Build the stepping tab; returns (layout, actions)."""
    input_box = TextInput(title="Your list (1 to 12 whole numbers)", value=DEFAULT_INPUT,
                          width=CONTROL_WIDTH)
    preset = Select(title="Preset", value="random", options=list(PRESETS), width=CONTROL_WIDTH)
    random_length = Slider(start=8, end=12, value=8, step=1, title="Random list length",
                           width=CONTROL_WIDTH)
    guess = Select(title="Your guess: which sort needs fewer comparisons?",
                   value="bubble", options=[("bubble", "Bubble sort"), ("quick", "Quicksort")],
                   width=CONTROL_WIDTH)
    run_button = Button(label="Run both sorts", button_type="primary", width=CONTROL_WIDTH)
    back_button = Button(label="Back", width=CONTROL_WIDTH // 2)
    forward_button = Button(label="Forward", width=CONTROL_WIDTH // 2)
    status = status_div()
    reveal = Div(text="", width=CONTROL_WIDTH)

    bubble_src = ColumnDataSource(data={"x": [], "value": [], "colour": []})
    quick_src = ColumnDataSource(data={"x": [], "value": [], "colour": []})
    bubble_count_src = ColumnDataSource(data={"step": [], "comparisons": []})
    quick_count_src = ColumnDataSource(data={"step": [], "comparisons": []})
    bubble_title = Div(text="")
    quick_title = Div(text="")

    bubble_trace = figure(title="Bubble sort: compared (yellow) and swapped (red)",
                          height=MAIN_HEIGHT, sizing_mode="stretch_width", tools="",
                          x_range=FactorRange(factors=[]),
                          x_axis_label="position", y_axis_label="list value")
    bubble_trace.vbar(x="x", top="value", width=0.8, color="colour", source=bubble_src)
    quick_trace = figure(title="Quicksort: pivot (blue), compared (yellow) and swapped (red)",
                         height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width", tools="",
                         x_range=FactorRange(factors=[]),
                         x_axis_label="position", y_axis_label="list value")
    quick_trace.vbar(x="x", top="value", width=0.8, color="colour", source=quick_src)
    band = quick_trace.varea(x=[0, 1], y1=[0, 0], y2=[0, 0], fill_alpha=0.12, color=PIVOT)
    band_src = band.data_source
    band_src.data = {"x": [0, 1], "y1": [0, 0], "y2": [0, 0]}

    bubble_count = figure(title="Bubble sort: comparisons so far", height=DIAGNOSTIC_HEIGHT,
                          sizing_mode="stretch_width", tools="",
                          x_axis_label="step", y_axis_label="comparisons so far")
    bubble_count.line(x="step", y="comparisons", color=BASE, line_width=2, source=bubble_count_src)
    quick_count = figure(title="Quicksort: comparisons so far", height=DIAGNOSTIC_HEIGHT,
                         sizing_mode="stretch_width", tools="",
                         x_axis_label="step", y_axis_label="comparisons so far")
    quick_count.line(x="step", y="comparisons", color=PIVOT, line_width=2, source=quick_count_src)

    state = {"run": None, "index": 0}

    def _show_index():
        run = state["run"]
        idx = state["index"]
        n = len(run["values"])
        b_rec = run["bubble"][min(idx, len(run["bubble"]) - 1)]
        q_rec = run["quick"][min(idx, len(run["quick"]) - 1)]
        labels = [str(i) for i in range(n)]
        bubble_trace.x_range.factors = labels
        quick_trace.x_range.factors = labels
        bubble_src.data = {"x": labels, "value": list(b_rec["state"]),
                           "colour": _bubble_colours(b_rec, n)}
        quick_src.data = {"x": labels, "value": list(q_rec["state"]),
                          "colour": _quick_colours(q_rec, n)}
        left, right = _sub_list_band(q_rec, n)
        band_src.data = {"x": [left, right], "y1": [min(run["values"]) - 1] * 2,
                         "y2": [max(run["values"]) + 1] * 2}
        bubble_count_src.data = {"step": list(range(idx + 1)),
                                 "comparisons": [r["count"] for r in run["bubble"][:idx + 1]]}
        quick_count_src.data = {"step": list(range(idx + 1)),
                                "comparisons": [r["count"] for r in run["quick"][:idx + 1]]}
        bubble_title.text = f"Bubble comparisons so far: {b_rec['count']}"
        quick_title.text = f"Quicksort comparisons so far: {q_rec['count']}"

    def _set_run(values):
        state["run"] = {"values": values,
                        "bubble": engine.trace_bubble(values),
                        "quick": engine.trace_quicksort(values)}
        state["index"] = 0
        storage[STEPPING_RUN] = state["run"]
        storage[STEPPING_INDEX] = 0

    def _reveal():
        run = state["run"]
        b_total = run["bubble"][-1]["count"]
        q_total = run["quick"][-1]["count"]
        fewer = "bubble" if b_total < q_total else "quick" if q_total < b_total else "tie"
        if fewer == "tie":
            verdict = "Both sorts made the same number of comparisons."
        else:
            right = fewer == guess.value
            name = "Bubble sort" if fewer == "bubble" else "Quicksort"
            verdict = (f"{name} needed fewer comparisons. Your guess was "
                       f"{'right' if right else 'not right'}.")
        reveal.text = (f"<b>True counts:</b> bubble {b_total}, quicksort {q_total}. {verdict}")

    def run():
        try:
            values = engine.parse_list(input_box.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        _set_run(values)
        _show_index()
        _reveal()
        status.text = ok("Both sorts ran on the same list.")

    def load_preset():
        values = engine.make_preset(preset.value, random_length.value, 42)
        input_box.value = ", ".join(str(v) for v in values)

    def step_forward():
        if state["run"] is None:
            status.text = error("Press Run both sorts first.")
            return
        last = max(len(state["run"]["bubble"]), len(state["run"]["quick"])) - 1
        state["index"] = min(state["index"] + 1, last)
        storage[STEPPING_INDEX] = state["index"]
        _show_index()

    def step_back():
        if state["run"] is None:
            status.text = error("Press Run both sorts first.")
            return
        state["index"] = max(state["index"] - 1, 0)
        storage[STEPPING_INDEX] = state["index"]
        _show_index()

    def refresh():
        stored = storage.get(STEPPING_RUN)
        if stored is not None:
            state["run"] = stored
            state["index"] = storage.get(STEPPING_INDEX, 0)
            _show_index()

    preset.on_change("value", lambda attr, old, new: load_preset())
    random_length.on_change("value", lambda attr, old, new: load_preset())
    run_button.on_click(run)
    forward_button.on_click(step_forward)
    back_button.on_click(step_back)

    controls = column(
        section_label("Your list"), input_box, preset, random_length, guess,
        run_button, row(back_button, forward_button, sizing_mode="stretch_width"), status, reveal,
        width=CONTROL_WIDTH + 20)
    main = column(bubble_trace, section_label("Bubble sort"), bubble_title,
                  sizing_mode="stretch_width")
    diagnostics = row(quick_trace, bubble_count, quick_count, sizing_mode="stretch_width")
    layout = row(controls,
                 column(main, quick_trace, bubble_count, quick_count, quick_title,
                        sizing_mode="stretch_width"),
                 sizing_mode="stretch_width")
    actions = {"run": run, "step_back": step_back, "step_forward": step_forward,
               "refresh": refresh, "load_preset": load_preset}
    return layout, actions
