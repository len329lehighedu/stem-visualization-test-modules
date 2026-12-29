"""Input validation shared by all tabs."""
import math

N_MIN = 1
N_MAX = 1000
ZOOM_MIN = 0.02
ZOOM_MAX = 1.0


def validate_n(value):
    """Return N as int in 1..1000; raise ValueError with a readable message otherwise."""
    if isinstance(value, bool):
        raise ValueError("N must be an integer between 1 and 1000.")
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value) or not value.is_integer():
            raise ValueError("N must be an integer between 1 and 1000.")
        value = int(value)
    if not isinstance(value, int):
        raise ValueError("N must be an integer between 1 and 1000.")
    if value < N_MIN or value > N_MAX:
        raise ValueError("N must be an integer between 1 and 1000.")
    return int(value)


def validate_zoom(value):
    """Return zoom half-width as float in (0.02, 1.0]; raise ValueError otherwise."""
    if isinstance(value, bool):
        raise ValueError("Zoom half-width must be between 0.02 and 1.0 rad.")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError("Zoom half-width must be between 0.02 and 1.0 rad.")
    if math.isnan(v) or v <= ZOOM_MIN or v > ZOOM_MAX:
        raise ValueError("Zoom half-width must be between 0.02 and 1.0 rad.")
    return v
