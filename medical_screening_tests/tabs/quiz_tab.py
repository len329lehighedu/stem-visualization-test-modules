"""Quiz tab: four questions, scored with per-answer feedback."""

from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Select

from module_theme import CONTROL_WIDTH, section_label, status_div
from tabs.explore_tab import error, ok

TAB = {"title": "Quiz"}
NO_ANSWER = "(choose an answer)"


def quiz_tab_layout(engine, storage):
    """Build the Quiz tab and return (TabPanel, actions)."""
    items = engine.quiz()
    selects = []
    for i, item in enumerate(items):
        options = [NO_ANSWER] + list(item["options"])
        selects.append(
            Select(title=f"Question {i + 1}: {item['prompt']}", value=NO_ANSWER, options=options, width=CONTROL_WIDTH)
        )
    submit = Button(label="Check my answers", button_type="primary", width=CONTROL_WIDTH)
    score_box = Div(width=600, text="")
    feedback_box = Div(width=600, text="")
    status = status_div()
    score_source = ColumnDataSource(data=dict(question=["Q1", "Q2", "Q3", "Q4"], result=[0, 0, 0, 0]))

    def chosen_indices():
        """Map each chosen option label to its index in that question's own options."""
        indices = []
        for sel, item in zip(selects, items):
            if sel.value == NO_ANSWER:
                indices.append(None)
            else:
                indices.append(list(item["options"]).index(sel.value))
        return indices

    def submit_answers():
        try:
            answers = chosen_indices()
        except ValueError:
            status.text = error("Could not read your answers; choose them again.")
            return
        result = engine.score(answers)
        score_source.data = dict(question=["Q1", "Q2", "Q3", "Q4"], result=[1 if c else 0 for c in result["correct"]])
        score_box.text = f"<h3>Your score: {result['score']} out of {result['out_of']}</h3>"
        lines = []
        for i, text in enumerate(result["feedback"]):
            mark = "Correct" if result["correct"][i] else "Not quite"
            lines.append(f"<p><b>Question {i + 1} ({mark}):</b> {text}</p>")
        feedback_box.text = "".join(lines)
        if any(a is None for a in answers):
            status.text = ok("Some questions were not answered; they count as wrong.")
        else:
            status.text = ok("Answers checked.")

    submit.on_click(submit_answers)

    # Feedback sits below the four questions, so no prompt is overlapped.
    controls = column(section_label("Your answers"), *selects, submit, status, width=CONTROL_WIDTH + 20)
    main = column(section_label("Score"), score_box, feedback_box, sizing_mode="stretch_width")
    layout = column(row(controls, main, sizing_mode="stretch_width"), sizing_mode="stretch_width")
    actions = {"submit": submit_answers}
    return layout, actions
