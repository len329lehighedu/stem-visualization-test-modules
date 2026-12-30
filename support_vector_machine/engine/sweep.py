"""C or gamma sweep on a fixed split: train and test accuracy per value."""
from engine.model import Engine

GRID = (0.01, 0.1, 1.0, 10.0, 100.0)


def run(split, kernel, parameter, values=GRID, fixed_c=1.0, fixed_gamma=1.0):
    """Return list of (value, train_accuracy, test_accuracy), at most 5 refits.

    parameter 'C' varies C and holds gamma at fixed_gamma;
    parameter 'gamma' varies gamma and holds C at fixed_c.
    fixed_c and fixed_gamma are the values held constant during the sweep.
    """
    if parameter not in ("C", "gamma"):
        raise ValueError("Sweep parameter must be C or gamma.")
    values = list(values)[:5]
    engine = Engine()
    rows = []
    for v in values:
        if parameter == "C":
            model = engine.fit(split, kernel, c=v, gamma=fixed_gamma)
        else:
            model = engine.fit(split, kernel, c=fixed_c, gamma=v)
        rows.append((float(v), model["train_accuracy"], model["test_accuracy"]))
    return rows
