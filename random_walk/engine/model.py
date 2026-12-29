"""Seeded simulation of symmetric 1D random walks and diffusion checks."""

import numpy as np
from scipy.stats import norm

N_STEPS_MAX = 200
REFERENCE_T = 25


class Engine:
    """Simulate walkers and compute spread, histogram and doubling statistics."""

    def simulate(self, n_walkers: int, step_size: float, n_steps: int, seed: int) -> np.ndarray:
        """Return cumulative positions of shape (n_walkers, n_steps+1).

        Each step is +/-step_size with equal probability, independently.
        Column 0 is the common start at zero.
        """
        if n_walkers < 1 or n_steps < 1:
            raise ValueError("n_walkers and n_steps must be positive.")
        rng = np.random.default_rng(seed)
        signs = rng.integers(0, 2, size=(n_walkers, n_steps), dtype=np.int8) * 2 - 1
        steps = signs.astype(np.float64) * float(step_size)
        positions = np.zeros((n_walkers, n_steps + 1), dtype=np.float64)
        np.cumsum(steps, axis=1, out=positions[:, 1:])
        return positions

    def rms_spread(self, positions: np.ndarray) -> np.ndarray:
        """Return sqrt(mean(position^2)) over walkers for each time t."""
        return np.sqrt(np.mean(positions ** 2, axis=0))

    def theory_rms(self, t, step_size: float) -> np.ndarray:
        """Return the analytic spread step_size*sqrt(t)."""
        return float(step_size) * np.sqrt(np.asarray(t, dtype=np.float64))

    def histogram(self, positions_at_t, step_size: float, bin_width: float, t: int):
        """Return counts, bin edges and the expected counts from Normal(0, s*sqrt(t)) at bin centres.

        Bins are at least 2*step_size wide to avoid lattice parity artefacts.
        The density is scaled to counts per bin, so it can be drawn over the histogram.
        """
        if bin_width < 2 * step_size:
            raise ValueError("bin_width must be at least 2*step_size.")
        if t < 1:
            raise ValueError("t must be at least 1 to have a spread.")
        positions_at_t = np.asarray(positions_at_t, dtype=np.float64)
        t_max = float(np.max(np.abs(positions_at_t))) if positions_at_t.size else 0.0
        half = max(t_max, bin_width) + bin_width
        n_bins = int(np.ceil(2 * half / bin_width))
        edges = -half + bin_width * np.arange(n_bins + 1)
        counts, edges = np.histogram(positions_at_t, bins=edges)
        centres = 0.5 * (edges[:-1] + edges[1:])
        # Theoretical sigma of the position after t steps: s*sqrt(t).
        sigma = float(step_size) * np.sqrt(t)
        density = positions_at_t.size * norm.pdf(centres, loc=0.0, scale=sigma) * bin_width
        return counts, edges, density

    def doubling_table(self, rms, step_size: float, reference_t: int = REFERENCE_T):
        """Return rows with theoretical and measured time to reach 2x the reference RMS.

        Theory: t_double = 4*t0. Measured: first t where RMS >= 2*RMS(t0).
        """
        rms = np.asarray(rms, dtype=np.float64)
        if reference_t < 1 or reference_t >= rms.size:
            raise ValueError("reference_t must lie inside the simulated range.")
        target = 2.0 * rms[reference_t]
        hits = np.nonzero(rms[reference_t:] >= target)[0]
        measured = int(hits[0] + reference_t) if hits.size else None
        theory = 4 * reference_t
        ratio = (measured / reference_t) if measured is not None else None
        return [
            {
                "quantity": "time to double spread",
                "reference_t": reference_t,
                "theory_t": theory,
                "measured_t": measured,
                "ratio_to_4": ratio,
            }
        ]

    def guess_ratio(self, rms, t: int) -> float:
        """Return RMS(2t)/RMS(t)."""
        rms = np.asarray(rms, dtype=np.float64)
        if t < 1 or 2 * t >= rms.size:
            raise ValueError("t must satisfy 1 <= t and 2t inside the simulated range.")
        return float(rms[2 * t] / rms[t])
