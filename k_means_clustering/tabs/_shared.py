"""Helpers shared by the tabs: data loading, column choice, status text, colours."""
import base64

from bokeh.models import Div

from engine.check_datafile import classify_columns
from engine.examples import make_example
from engine.prepare import clean

CLUSTER_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                  "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def _html(text: str, error: bool) -> str:
    color = "#b00020" if error else "#333333"
    return f'<p style="color:{color}">{text}</p>'


def status(text: str, error: bool = False) -> Div:
    """A status line; errors are shown in red."""
    return Div(text=_html(text, error), width=420)


def set_message(div: Div, text: str, error: bool = False) -> None:
    """Replace the text of a status line."""
    div.text = _html(text, error)


def load_frame(storage: dict):
    """Return the DataFrame chosen on the Data tab (uploaded or example)."""
    if storage.get("upload") is not None:
        return storage["upload"]
    return make_example(storage.get("example") or "blobs")


def active_frame(storage: dict):
    """Return the stored active frame; a failed upload is reported, not hidden."""
    if storage.get("upload_error"):
        raise ValueError(storage["upload_error"])
    if storage.get("frame") is None:
        storage["frame"] = load_frame(storage)
    return storage["frame"]


def pick_pair(storage: dict, frame) -> tuple:
    """Return (x, y, numeric_columns). The stored choice wins while it is still valid."""
    types = classify_columns(frame)
    nums = [c for c, v in types.items() if v["type"] == "numeric"]
    if len(nums) < 2:
        raise ValueError("At least two numeric columns are needed to cluster.")
    x = storage.get("x_col")
    if x not in nums:
        x = nums[0]
    y = storage.get("y_col")
    if y not in nums:
        y = next(c for c in nums if c != x)
    if x == y:
        raise ValueError("X and Y must be two different columns.")
    return x, y, nums


def prepared(storage: dict):
    """Clean the chosen pair with the current missing-value and standardize settings."""
    frame = active_frame(storage)
    x, y, _ = pick_pair(storage, frame)
    return clean(frame, x, y, storage.get("missing_strategy", "drop"),
                 bool(storage.get("standardize", False)))


def decode_upload(b64: str) -> bytes:
    """Decode a Bokeh FileInput base64 value."""
    return base64.b64decode(b64)
