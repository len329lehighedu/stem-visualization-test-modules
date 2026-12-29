"""Helpers shared by the tabs: map and curve drawing from a cached timeline."""
import numpy as np
from bokeh.models import ColumnDataSource

STATE_COLOURS = {"S": "#9aa0a6", "I": "#d93025", "R": "#188038", "V": "#1a73e8", "D": "#202124"}
STATE_LABELS = {"S": "susceptible", "I": "infected", "R": "recovered", "V": "vaccinated", "D": "dead"}


def empty_map_source():
    return ColumnDataSource(dict(x=[], y=[], colour=[], label=[]))


def map_data(timeline, step_index):
    """Per-person snapshot at a playback frame, coloured by state."""
    snap = timeline["snapshots"][step_index]
    person = timeline["person"]
    codes = ["S", "I", "R", "V", "D"]
    labels = np.array([codes[c] for c in snap])
    return {
        "x": person["x"],
        "y": person["y"],
        "colour": [STATE_COLOURS[c] for c in labels],
        "label": [STATE_LABELS[c] for c in labels],
    }


def frame_for_day(timeline, day):
    """Index of the playback snapshot nearest to the given day."""
    steps = np.asarray(timeline["snap_steps"])
    target = int(round(day / 0.25))
    return int(np.argmin(np.abs(steps - target)))


def curve_data(timeline):
    c = timeline["counts"]
    return dict(day=timeline["times"], susceptible=c["S"], infected=c["I"], recovered=c["R"])


def peak_infected(timeline):
    return int(np.max(timeline["counts"]["I"]))
