"""Settings dataclass with defaults from the UI specification."""
from dataclasses import dataclass, replace

N_PEOPLE = 400
INITIAL_CASES = 3
SEVERE_FRACTION = 0.15
DEATH_WITH_BED = 0.05
DEATH_WITHOUT_BED = 0.30
MAX_DAYS = 160
TOWN_SEED = 7


@dataclass(frozen=True)
class OutbreakSettings:
    """User-facing settings. Percent sliders are converted to fractions here."""
    vaccination_coverage: float = 0.0
    vaccine_efficacy: float = 0.9
    isolation_delay_days: int = 14
    isolation_compliance: float = 0.8
    hospital_beds: int = 15
    r0: float = 3.0
    infectious_days: int = 5
    seed: int = 1

    @classmethod
    def from_percent(cls, coverage_pct=0, efficacy_pct=90, delay=14,
                     compliance_pct=80, beds=15, r0=3.0, infectious_days=5, seed=1):
        """Build settings from slider values (percent converted to fractions)."""
        return cls(vaccination_coverage=float(coverage_pct) / 100.0,
                   vaccine_efficacy=float(efficacy_pct) / 100.0,
                   isolation_delay_days=int(delay),
                   isolation_compliance=float(compliance_pct) / 100.0,
                   hospital_beds=int(beds), r0=float(r0),
                   infectious_days=int(infectious_days), seed=int(seed))

    def with_changes(self, **kwargs):
        """Return a copy with some fields replaced."""
        return replace(self, **kwargs)
