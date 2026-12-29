"""Input validation with readable errors; no Bokeh imports."""
import math


def _finite_number(name: str, value) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number.")
    return x


def validate_inputs(deposit=None, annual_rate=None, years=None, monthly_deposit=None,
                    inflation_rate=None, guess=None, **_) -> None:
    """Raise ValueError with a readable message for invalid inputs."""
    if deposit is not None and _finite_number("Deposit", deposit) < 0:
        raise ValueError("Deposit must be zero or positive.")
    if annual_rate is not None and _finite_number("Annual rate", annual_rate) < 0:
        raise ValueError("Annual rate must be zero or positive.")
    if monthly_deposit is not None and _finite_number("Monthly deposit", monthly_deposit) < 0:
        raise ValueError("Monthly deposit must be zero or positive.")
    if inflation_rate is not None and _finite_number("Inflation", inflation_rate) < 0:
        raise ValueError("Inflation must be zero or positive.")
    if years is not None:
        y = _finite_number("Years", years)
        if y != int(y) or not (1 <= int(y) <= 50):
            raise ValueError("Years must be a whole number from 1 to 50.")
    if guess is not None:
        _finite_number("Your guess", guess)
