"""Thin object the tabs use to reach the engine functions."""
from engine import model, simulate, fitting, experiment, check_inputs


class Engine:
    """Groups the engine modules so tabs receive one object."""

    model = model
    simulate = simulate
    fitting = fitting
    experiment = experiment
    check_inputs = check_inputs
