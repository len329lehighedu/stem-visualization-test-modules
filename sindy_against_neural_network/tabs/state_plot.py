"""One plot of every state of a run: a solid reference and a dashed model curve per state."""
import numpy as np
from bokeh.models import ColumnDataSource

from engine.check_datafile import MAX_STATES

COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#17becf")


class StateLines:
    """Draws the states of one run at a time; every show() or clear() replaces what was there."""

    def __init__(self, fig, model_label):
        self.fig = fig
        self.model_label = model_label
        self.source = ColumnDataSource(data=self._empty())
        self.pairs = []
        for k in range(MAX_STATES):
            ref = fig.line("t", "t%d" % (k + 1), source=self.source, color=COLORS[k],
                           legend_label="reference %d" % (k + 1))
            model = fig.line("t", "p%d" % (k + 1), source=self.source, color=COLORS[k], line_dash="dashed",
                             legend_label="model %d" % (k + 1))
            self.pairs.append((ref, model))
        self._legend([], "")

    @staticmethod
    def _empty():
        cols = {"t": []}
        for k in range(MAX_STATES):
            cols["t%d" % (k + 1)] = []
            cols["p%d" % (k + 1)] = []
        return cols

    def _legend(self, names, ref_label):
        """Name the curves that are drawn and hide the others; ref_label '' means no reference curve."""
        items = self.fig.legend[0].items
        for k, (ref, model) in enumerate(self.pairs):
            used = k < len(names)
            name = names[k] if used else ""
            for item, line, label in ((items[2 * k], ref, ref_label), (items[2 * k + 1], model, self.model_label)):
                line.visible = item.visible = used and bool(label)
                item.label = {"value": "%s %s" % (name, label)}

    def show(self, title, names, t, model, ref=None, ref_label="truth"):
        """Replace the curves with this run's."""
        blank = np.full(len(t), np.nan)
        cols = {"t": t}
        for k in range(MAX_STATES):
            used = k < len(names)
            cols["t%d" % (k + 1)] = ref[:, k] if used and ref is not None else blank
            cols["p%d" % (k + 1)] = model[:, k] if used else blank
        self.source.data = cols
        self._legend(names, ref_label if ref is not None else "")
        self.fig.title.text = title

    def clear(self, title):
        """Take every curve away and say in the title why there is none."""
        self.source.data = self._empty()
        self._legend([], "")
        self.fig.title.text = title
