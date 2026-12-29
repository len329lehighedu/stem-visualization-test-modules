"""Helpers shared by the three tabs: session access, status text and drawing data."""
import numpy as np
from bokeh.models import CDSView, IndexFilter

from engine import gp


def draw_zones(plot, source):
    """Grey extrapolation shading: one quad per zone, low (row 0) and high (row 1).

    Each quad reads the left and right columns of its own row, so the two zones
    are drawn separately. Bokeh's automatic selection, nonselection and muted copies
    are switched off so each zone is exactly one glyph.
    """
    for row in (0, 1):
        renderer = plot.quad(left="left", right="right", top=1e3, bottom=-1e3, source=source,
                             view=CDSView(filter=IndexFilter([row])),
                             fill_color="grey", fill_alpha=0.15, line_alpha=0)
        renderer.selection_glyph = None
        renderer.nonselection_glyph = None
        renderer.muted_glyph = None


def get_session(engine, storage):
    """Return the shared Session stored under storage['run'], creating it if needed."""
    if "run" not in storage:
        storage["run"] = engine.new_session()
    return storage["run"]


def error_text(message):
    """Visible red status line for a validation or budget message."""
    return f'<span style="color:#b00020">{message}</span>'


def ok_text(message):
    """Neutral status line."""
    return f'<span>{message}</span>'


def measured_arrays(session):
    """Measured temperatures and rates as arrays."""
    return np.array(session.temps), np.array(session.rates)


def band_data(fit):
    """Column data for the mean and band on the grid."""
    return dict(x=fit["temperature"], mean=fit["mean"], lower=fit["lower"], upper=fit["upper"])


def zone_data(fit_zone):
    """Column data for the grey extrapolation shading (left and right zones)."""
    (low_a, low_b), (high_a, high_b) = fit_zone
    return dict(left=[low_a, high_a], right=[low_b, high_b])


def reference_grid():
    """The 400-point grid in K, re-exported for convenience."""
    return gp.grid_temps()
