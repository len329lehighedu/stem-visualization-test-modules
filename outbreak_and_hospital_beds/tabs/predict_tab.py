"""Predict tab: record a guess before the run, then compare."""
from bokeh.models import ColumnDataSource, Button, Slider, TextInput, Span, Div
from bokeh.plotting import figure
from bokeh.layouts import column

from module_theme import control_panel, tab_layout, status_div, ok, error
from engine.settings import OutbreakSettings
from engine.simulate import run_outbreak
from engine.metrics import peak, final_size
from engine.validate import validate_guess, validate_seed

TAB = {"order": 50, "id": "predict", "title": "Predict first"}


def predict_tab_layout(engine, storage):
    """Build the Predict tab. Returns (layout, actions)."""
    guess_final = TextInput(title="Your guess: final number infected", value="")
    guess_peak = TextInput(title="Your guess: peak number infected", value="")
    lock_btn = Button(label="Lock guess")
    run_btn = Button(label="Run", button_type="primary")
    seed_in = TextInput(title="Random seed", value="1")
    coverage = Slider(title="Vaccination coverage (% of town)", start=0, end=95, value=0, step=5)
    delay = Slider(title="Isolation delay (days after infectious)", start=0, end=14, value=14, step=1)
    status = status_div()

    curve_src = ColumnDataSource(dict(day=[], infected=[]))
    p = figure(title="Your guess against the actual outbreak", sizing_mode="stretch_width", height=380,
               x_axis_label="day", y_axis_label="number of people")
    p.line("day", "infected", color="#d9473c", legend_label="Infected", source=curve_src, line_width=2)
    guess_peak_span = Span(location=0, dimension="width", line_color="#4a7bd0", line_dash="dashed", line_width=2)
    guess_final_span = Span(location=0, dimension="width", line_color="#333333", line_dash="dotted", line_width=2)
    p.add_layout(guess_peak_span)
    p.add_layout(guess_final_span)

    def lock():
        try:
            fin = validate_guess(guess_final.value)
            pk = validate_guess(guess_peak.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        storage["guess"] = {"final": fin, "peak": pk}
        guess_peak_span.location = float(pk)
        guess_final_span.location = float(fin)
        status.text = ok("Guess recorded. Now press Run.")

    def run():
        if "guess" not in storage:
            status.text = error("Lock your guess first, then run.")
            return
        try:
            seed = validate_seed(seed_in.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        settings = OutbreakSettings.from_percent(coverage_pct=coverage.value, delay=delay.value, seed=seed)
        res = run_outbreak(settings)
        storage["run"] = {"settings": settings, "result": res}
        c = res.counts
        curve_src.data = dict(day=c["day"], infected=c["I"])
        pk, _ = peak(res)
        g = storage["guess"]
        status.text = ok(f"Actual final size {final_size(res)} (your guess {g['final']}); actual peak {pk} (your guess {g['peak']}).")

    def refresh():
        if "run" not in storage:
            curve_src.data = dict(day=[], infected=[])

    lock_btn.on_click(lock)
    run_btn.on_click(run)

    panel = control_panel(("Guess", [guess_final, guess_peak, lock_btn]),
                          ("Run", [run_btn, seed_in]),
                          ("Measures", [coverage, delay]),
                          ("Status", [status]))
    layout = tab_layout(panel, column(p, sizing_mode="stretch_width"), intro="Choose a measure and write your guess before you run. The guess is recorded before the run starts.")
    return layout, {"lock": lock, "run": run, "refresh": refresh}
