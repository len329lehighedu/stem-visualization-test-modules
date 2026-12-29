"""Built-in example dataset: 150 simulated rows with a fixed seed.

Six numeric variables in two correlated blocks, plus one large-unit currency
variable, and a text group column used only for colouring.
"""
import numpy as np
import pandas as pd

SEED = 0
N_ROWS = 150


def load_example() -> pd.DataFrame:
    """Return the built-in dataset with a fixed seed."""
    rng = np.random.default_rng(SEED)
    # Block 1: body size. height and weight share a strong common factor.
    size = rng.normal(0.0, 1.0, N_ROWS)
    height = 170 + 9 * size + rng.normal(0, 0.45, N_ROWS)
    weight = 70 + 11 * size + rng.normal(0, 0.55, N_ROWS)
    # Block 2: fitness. three correlated tests driven by one factor.
    fit = rng.normal(0.0, 1.0, N_ROWS)
    run_time = 30 - 4 * fit + rng.normal(0, 0.5, N_ROWS)
    push_ups = 25 + 6 * fit + rng.normal(0, 0.6, N_ROWS)
    sit_reach = 20 + 3 * fit + rng.normal(0, 0.7, N_ROWS)
    # Large-unit variable: income in currency units, weakly linked to size.
    income = 30000 + 4000 * size + rng.normal(0, 3500, N_ROWS)
    group = np.where(size > 0, "group A", "group B")
    return pd.DataFrame({
        "height_cm": height,
        "weight_kg": weight,
        "run_time_s": run_time,
        "push_ups": push_ups,
        "sit_reach_cm": sit_reach,
        "income_currency": income,
        "group": group,
    })


EXAMPLE_NUMERIC = ["height_cm", "weight_kg", "run_time_s", "push_ups", "sit_reach_cm", "income_currency"]
