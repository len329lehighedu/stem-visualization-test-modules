"""Facade used by the tabs: wraps the engine functions behind one object."""
from engine.validate import validate_inputs
from engine.simulate import run_outbreak
from engine.sweep import coverage_sweep
from engine.analytic import final_size
from engine.tree import tree_layout
from engine.compare import pair_curves
from engine.predict import record_prediction, reveal


class Engine:
    """Thin object exposing the engine functions to the tabs."""

    validate_inputs = staticmethod(validate_inputs)
    run_outbreak = staticmethod(run_outbreak)
    coverage_sweep = staticmethod(coverage_sweep)
    final_size = staticmethod(final_size)
    tree_layout = staticmethod(tree_layout)
    pair_curves = staticmethod(pair_curves)
    record_prediction = staticmethod(record_prediction)
    reveal = staticmethod(reveal)
