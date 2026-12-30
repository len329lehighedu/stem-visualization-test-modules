"""Single validator for user settings, shared by every tab."""
import math


def _number(name, value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number.")
    return x


def validate_settings(alpha, gamma, epsilon, step_cost, n_episodes):
    """Raise ValueError with a readable message for any out-of-range setting."""
    a = _number("Learning rate alpha", alpha)
    g = _number("Discount gamma", gamma)
    e = _number("Exploration epsilon", epsilon)
    s = _number("Step cost", step_cost)
    if not 0.0 <= a <= 1.0:
        raise ValueError("Learning rate alpha must lie between 0 and 1.")
    if not 0.0 <= g <= 1.0:
        raise ValueError("Discount gamma must lie between 0 and 1.")
    if not 0.0 <= e <= 1.0:
        raise ValueError("Exploration epsilon must lie between 0 and 1.")
    # The slider ranges: step cost 0 to 0.1, episodes 50 to 2000 (the Learn tab's slider starts at 50).
    if not 0.0 <= s <= 0.1:
        raise ValueError("Step cost must lie between 0 and 0.1.")
    n = _number("Number of episodes", n_episodes)
    if n != int(n) or not 50 <= int(n) <= 2000:
        raise ValueError("Number of episodes must be a whole number from 50 to 2000.")
