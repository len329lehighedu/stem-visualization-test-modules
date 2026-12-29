"""Thin Engine object wrapping the session and the GP functions for the tabs."""
from engine.run import Session, OVERFIT_PRESET  # noqa: F401
from engine import checks, simulate, gp  # noqa: F401


class Engine:
    """Factory for per-session state; keeps the tabs independent of module layout."""

    OVERFIT_PRESET = OVERFIT_PRESET

    def new_session(self):
        """Return a fresh Session with the 5 starting measurements."""
        return Session()

    def validate_settings(self, length_scale, noise_sd):
        """Delegate to checks.validate_settings."""
        return checks.validate_settings(length_scale, noise_sd)

    def validate_temperature(self, value):
        """Delegate to checks.validate_temperature."""
        return checks.validate_temperature(value)
