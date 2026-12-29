"""Plot style and layout sizes shared by every tab (Module Foundry design kit, after the SINDy module).

Use these instead of choosing sizes and colours per plot, so every tab of every module reads the same way:

    from module_theme import THEME, CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, COLORS, PALETTE, section_label, status_div
    curdoc().theme = THEME          # once, in the entry file, before add_root
"""

from bokeh.models import Div
from bokeh.palettes import Category10
from bokeh.themes import Theme

CONTROL_WIDTH = 320       # left column of controls in every tab
MAIN_HEIGHT = 500         # the tab's main plot (sizing_mode="stretch_width")
DIAGNOSTIC_HEIGHT = 280   # up to three diagnostic plots in one row below the main plot
PALETTE = list(Category10[10])

# One meaning, one colour, in every tab.
COLORS = {
    "train": "#1f77b4",       # training data / fitted on
    "validation": "#ff7f0e",  # held-out data
    "truth": "#2c3e50",       # exact or reference solution
    "prediction": "#d62728",  # model output
    "accent": "#2ca02c",
    "muted": "#8a94a0",
}
FOCUS_WIDTH, CONTEXT_WIDTH = 2.8, 1.3   # line widths: the selected series and the others

THEME = Theme(json={
    "attrs": {
        "Plot": {"background_fill_color": "#ffffff", "border_fill_color": "#ffffff", "outline_line_color": "#e2e6ea",
                 "min_border_left": 50},
        "Title": {"text_font_size": "14px", "text_color": "#2c3e50", "text_font_style": "bold"},
        "Axis": {"axis_label_text_font_size": "13px", "axis_label_text_color": "#4f5f6f", "axis_label_text_font_style": "normal",
                 "major_label_text_font_size": "12px", "major_label_text_color": "#4f5f6f", "axis_line_color": "#b8c2cc",
                 "major_tick_line_color": "#b8c2cc", "minor_tick_line_color": None},
        "Grid": {"grid_line_color": "#eef1f4"},
        "Legend": {"label_text_font_size": "12px", "background_fill_alpha": 0.85, "border_line_color": "#e2e6ea",
                   "location": "top_right", "click_policy": "hide"},
    }
})


def section_label(text: str) -> Div:
    """A small uppercase heading between rows of a tab, e.g. section_label("Residual analysis")."""
    return Div(text=f"<b>{text.upper()}</b>", styles={"color": "#2c3e50", "font-size": "13px", "letter-spacing": "0.06em",
                                                    "margin": "18px 0 4px"})


def status_div(text: str = "") -> Div:
    """A status line under the controls; set .text with ok(...) or error(...)."""
    return Div(text=text, styles={"font-size": "13px", "color": "#4f5f6f", "padding": "4px 0"})


def ok(message: str) -> str:
    return f"<span style='color:#247008'>{message}</span>"


def error(message: str) -> str:
    return f"<span style='color:#c0392b'>&#9888; {message}</span>"
