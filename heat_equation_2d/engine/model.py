"""Engine: material table, two plate runs (stable and unstable), probe history."""

import numpy as np

from engine.check_inputs import validate_inputs
from engine.heat_solver import (L_DEFAULT, dt_max, grid_spacing, is_diverged,
                                max_abs, r_number, sign_alternation, step,
                                total_heat)
from engine.presets import PRESETS, add_spot

MATERIALS = {"copper": 1.11e-4, "steel": 1.2e-5, "glass": 3.4e-7}
MAX_STEPS_PER_CALL = 50
HISTORY_LIMIT = 2000
STABLE_FRACTION = 0.8
UNSTABLE_FRACTION = 1.2
GROWTH_BOUND = 1e6


class PlateRun:
    """State of one plate: field, dt, step counter, histories."""

    def __init__(self, field, dt, boundary, alpha, N, label):
        self.label = label
        self.field = np.array(field, dtype=np.float64)
        self.initial_max = float(np.max(np.abs(self.field)))
        self.dt = dt
        self.boundary = boundary
        self.alpha = alpha
        self.N = N
        self.r = r_number(alpha, dt, N, L_DEFAULT)
        self.step_count = 0
        self.time = 0.0
        self.diverged = False
        self.max_history = [(0, max_abs(self.field))]
        self.probe_series = []
        self.alternation_series = []
        self.probe_node = None

    def advance(self, n):
        """Advance up to n steps; freeze when diverged."""
        for _ in range(n):
            if self.diverged:
                break
            self._one()

    def _one(self):
        self.field = step(self.field, self.r, self.boundary)
        self.step_count += 1
        self.time = self.step_count * self.dt
        if is_diverged(self.field):
            self.diverged = True
        finite = bool(np.all(np.isfinite(self.field)))
        m = max_abs(self.field) if finite else float("inf")
        self.max_history.append((self.step_count, m))
        if self.probe_node is not None:
            i, j = self.probe_node
            self.probe_series.append((self.time, float(self.field[i, j])))
            alt = sign_alternation(self.field) if finite else 1.0
            self.alternation_series.append((self.time, alt))
            self.alternation_series = self.alternation_series[-HISTORY_LIMIT:]
        self.max_history = self.max_history[-HISTORY_LIMIT:]
        self.probe_series = self.probe_series[-HISTORY_LIMIT:]

    def growth_factor(self):
        """Ratio of current max|T| to the initial max|T| (inf when non-finite)."""
        if self.initial_max == 0.0:
            return 0.0
        return self.max_history[-1][1] / self.initial_max


class Engine:
    """Owns the material choice, settings and the two plate runs."""

    def __init__(self):
        self.material = "steel"
        self.alpha = MATERIALS[self.material]
        self.N = 31
        self.boundary = "fixed_cold"
        self.dt = 0.8 * dt_max(self.N, self.alpha, L_DEFAULT)
        self.spots = []
        self.spot_temperature = 100.0
        self.spot_radius = 0.05
        self.stable = None
        self.unstable = None

    # settings ------------------------------------------------------
    def set_material(self, name):
        """Select a material; sets alpha from the table."""
        if name not in MATERIALS:
            raise ValueError("material must be copper, steel or glass")
        self.material = name
        self.alpha = MATERIALS[name]
        return self.alpha

    def set_diffusivity(self, alpha):
        """Override alpha with a positive finite value."""
        validate_inputs(self.N, alpha, self.dt, self.spot_temperature,
                        self.spot_radius, self.boundary)
        self.alpha = float(alpha)
        return self.alpha

    def dt_max(self, N=None, alpha=None):
        """Stability limit for the given (or current) grid and alpha."""
        return dt_max(self.N if N is None else N,
                      self.alpha if alpha is None else alpha, L_DEFAULT)

    def default_dt(self):
        """Default step: 0.8 times the current dt_max."""
        return STABLE_FRACTION * self.dt_max()

    def add_hot_spot(self, x, y):
        """Record a hot spot at fractional coordinates (x, y) in [0, 1]."""
        self.spots.append((float(x), float(y)))

    def clear_spots(self):
        """Remove all hot spots."""
        self.spots = []

    def use_preset(self, name):
        """Replace spots with a ready-made pattern."""
        if name not in PRESETS:
            raise ValueError("unknown preset")
        self.spots = list(PRESETS[name])

    def initial_field(self, N=None):
        """Build the starting field from the placed spots."""
        N = self.N if N is None else N
        field = np.zeros((N, N), dtype=np.float64)
        for x, y in self.spots:
            field = add_spot(field, x, y, self.spot_radius, self.spot_temperature)
        return field

    def check(self, dt=None):
        """Validate the current settings; raises ValueError."""
        validate_inputs(self.N, self.alpha, self.dt if dt is None else dt,
                        self.spot_temperature, self.spot_radius, self.boundary)

    # simulation ----------------------------------------------------
    def setup(self, N=None, alpha=None, dt=None, boundary=None, spots=None):
        """Create the two plate runs from the same field.

        Stable plate uses 0.8*dt_max, unstable plate uses the learner's dt when
        given; both start from the identical initial field.
        """
        if N is not None:
            self.N = int(N)
        if alpha is not None:
            self.alpha = float(alpha)
        if boundary is not None:
            self.boundary = boundary
        if spots is not None:
            self.spots = list(spots)
        if dt is not None:
            self.dt = float(dt)
        self.check(self.dt)
        field = self.initial_field()
        limit = self.dt_max()
        self.stable = PlateRun(field, STABLE_FRACTION * limit, self.boundary,
                               self.alpha, self.N, "stable")
        self.unstable = PlateRun(field, self.dt, self.boundary,
                                 self.alpha, self.N, "unstable")
        return self.stable, self.unstable

    def ensure_setup(self):
        """Create runs if none exist yet."""
        if self.stable is None:
            self.setup()

    def run_steps(self, n_requested):
        """Advance both plates by at most MAX_STEPS_PER_CALL steps."""
        self.ensure_setup()
        n = max(0, min(int(n_requested), MAX_STEPS_PER_CALL))
        self.stable.advance(n)
        self.unstable.advance(n)
        return n

    def single_step(self):
        """Advance exactly one step on both plates; returns the unstable field."""
        self.ensure_setup()
        self.stable.advance(1)
        self.unstable.advance(1)
        return self.unstable.field

    def reset(self):
        """Restart both plates from the current spots."""
        self.stable = None
        self.unstable = None
        self.ensure_setup()

    def set_probe(self, i, j):
        """Record probe history at node (i, j) for both plates."""
        self.ensure_setup()
        N = self.N
        if not (0 <= i < N and 0 <= j < N):
            raise ValueError("probe node outside the grid")
        for run in (self.stable, self.unstable):
            run.probe_node = (i, j)
            run.probe_series = []
            run.alternation_series = []

    def clear_probe(self):
        """Stop recording probe history."""
        self.ensure_setup()
        for run in (self.stable, self.unstable):
            run.probe_node = None
            run.probe_series = []
            run.alternation_series = []

    def probe(self):
        """Per-plate probe series and the unstable sign-alternation series."""
        self.ensure_setup()
        return {"stable": list(self.stable.probe_series),
                "unstable": list(self.unstable.probe_series),
                "alternation": list(self.unstable.alternation_series)}

    def growth_ok(self, bound=GROWTH_BOUND):
        """True when the unstable plate has grown by at least `bound` from its start."""
        self.ensure_setup()
        return self.unstable.growth_factor() >= bound

    def heat_series(self, boundary, n_steps=200):
        """Total heat per step for a given boundary, from the current spots."""
        field = self.initial_field()
        r = r_number(self.alpha, STABLE_FRACTION * self.dt_max(), self.N, L_DEFAULT)
        out = [(0, total_heat(field))]
        for k in range(1, n_steps + 1):
            field = step(field, r, boundary)
            out.append((k, total_heat(field)))
        return out

    def meter(self):
        """Stability meter values: dt, dt_max, and stable flag."""
        limit = self.dt_max()
        return {"dt": self.dt, "dt_max": limit,
                "stable": bool(self.dt <= limit)}

    def grid_length(self):
        """Grid spacing for the current N."""
        return grid_spacing(self.N, L_DEFAULT)
