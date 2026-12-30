"""Puts every tab of tabs/ into the app (Module Foundry design kit).

A tab is one file, `tabs/<id>_tab.py`, with

    TAB = {"title": "Cross-validation", "order": 50}

    def <id>_tab_layout(engine, storage):
        ...
        return layout, {"fit": fit, "refresh": refresh}

Adding a tab is adding a file: the entry never changes, so two people can add tabs at the same time.
"""

import importlib
import traceback
from pathlib import Path

from bokeh.models import TabPanel, Tabs

FOLDER = Path(__file__).resolve().parent / "tabs"


def find_tabs() -> list[tuple[str, str]]:
    """(id, title) of every tab in reading order: by `order`, then by name."""
    found = []
    for path in sorted(FOLDER.glob("*_tab.py")):
        name = path.stem.removesuffix("_tab")
        info = getattr(importlib.import_module(f"tabs.{path.stem}"), "TAB", {})
        found.append((info.get("order", 1000), name, info.get("title") or name.replace("_", " ").capitalize()))
    return [(name, title) for _order, name, title in sorted(found)]


def build_tabs(engine, storage) -> Tabs:
    """The app: one panel per tab file. Opening a tab calls its `refresh` action, when it has one."""
    panels, refreshers = [], []
    for name, title in find_tabs():
        built = getattr(importlib.import_module(f"tabs.{name}_tab"), f"{name}_tab_layout")(engine, storage)
        layout, actions = built if isinstance(built, tuple) else (built, {})
        panels.append(TabPanel(child=layout, title=title))
        refreshers.append((actions or {}).get("refresh"))
    tabs = Tabs(tabs=panels, sizing_mode="stretch_width")

    def opened(attr, old, new):
        if refreshers[new]:
            refreshers[new]()

    tabs.on_change("active", opened)
    if refreshers and refreshers[0]:  # the first tab is open already, so nobody clicks it: it stayed empty
        try:
            refreshers[0]()
        except Exception:  # as when a tab is clicked: the other tabs still open, and the log names the fault
            traceback.print_exc()
    return tabs
