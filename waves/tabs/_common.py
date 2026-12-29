"""Shared helpers for the wave tabs: status messages and safe callbacks."""

from __future__ import annotations

from bokeh.models import Div

from module_theme import COLORS as THEME_COLORS
from module_theme import error, ok, status_div

# The kit's colours are named by role; the wave plots need named wave colours too.
COLORS = {**THEME_COLORS,
          "wave1": THEME_COLORS["train"],
          "wave2": THEME_COLORS["validation"],
          "sum": THEME_COLORS["prediction"],
          "target": THEME_COLORS["truth"]}


def new_status():
    """Return a status Div for showing messages."""
    return status_div()


def show_ok(div, text: str) -> None:
    """Show a success or info message."""
    div.text = ok(text)


def show_error(div, text: str) -> None:
    """Show a visible error message without raising."""
    div.text = error(text)


def guarded(div, func):
    """Wrap a no-argument action so exceptions become visible messages."""
    def run():
        try:
            func()
        except Exception as exc:
            show_error(div, str(exc))
    return run


def as_div(text: str) -> Div:
    """Plain Div with the given text (used for intro notes)."""
    return Div(text=text, width=600)
