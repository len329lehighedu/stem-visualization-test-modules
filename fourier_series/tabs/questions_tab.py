"""Preguntas tab: predict-then-reveal about 1000 harmonics and the overshoot."""
from bokeh.layouts import column, row
from bokeh.models import Button, Div, RadioGroup

from module_theme import CONTROL_WIDTH, status_div

TAB = {"title": "Preguntas", "order": 5}

QUESTION = "Con 1000 armonicos, desaparece el sobreimpulso?"
CHOICES = ["Si, desaparece", "No, no desaparece"]
ANSWER_INDEX = 1
REVEAL_TEXT = ("No desaparece. Con 1000 armonicos el pico junto al salto se estrecha, "
               "pero su altura se mantiene cerca del 9 % del salto (aprox. 8,95 % del salto total).")


def questions_tab_layout(engine, storage):
    """Build the Preguntas tab. Returns (layout, actions)."""
    answer = Div(text="", width=CONTROL_WIDTH * 3)
    status = status_div()
    choice = RadioGroup(labels=CHOICES, active=0, width=CONTROL_WIDTH)
    reveal_btn = Button(label="Revelar respuesta", button_type="primary", width=CONTROL_WIDTH)

    def reveal():
        picked = choice.active
        if picked == ANSWER_INDEX:
            verdict = "Correcto."
        else:
            verdict = "Incorrecto."
        answer.text = f"<p><b>{verdict}</b> {REVEAL_TEXT}</p>"
        status.text = ""

    reveal_btn.on_click(reveal)

    layout = column(
        Div(text=f"<h3>{QUESTION}</h3>"),
        row(column(choice, reveal_btn, status, width=CONTROL_WIDTH + 20), answer, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"reveal": reveal}
