"""Engine wrapping the Fourier series for the tabs. No training; results are cached by key."""
import numpy as np

from engine import fourier_series as fs
from engine.check_input import validate_n, validate_zoom

GRID_POINTS = 4000
MSE_GRID_POINTS = 20001
HARMONIC_SHOW_MAX = 10


class Engine:
    """Computes plot arrays and metrics for a (wave, N, zoom) run."""

    def __init__(self):
        self._cache = {}

    def compute_run(self, wave, n, n_compare, zoom):
        """Return a dict with arrays and metrics for the given validated parameters."""
        n = validate_n(n)
        n_compare = validate_n(n_compare)
        zoom = validate_zoom(zoom)
        key = (wave, n, n_compare, round(zoom, 12))
        if key in self._cache:
            return self._cache[key]
        x = np.linspace(-np.pi, np.pi, GRID_POINTS)
        tgt = fs.target(wave, x)
        approx = fs.partial_sum(wave, n, x)
        approx_c = fs.partial_sum(wave, n_compare, x)
        error = tgt - approx
        b = fs.coefficients(wave, n)
        harmonics = []
        for k in range(1, min(n, HARMONIC_SHOW_MAX) + 1):
            harmonics.append(b[k - 1] * np.sin(k * x))
        grid_mse = np.linspace(-np.pi, np.pi, MSE_GRID_POINTS)
        result = {
            "x": x,
            "target": tgt,
            "approx": approx,
            "approx_compare": approx_c,
            "error": error,
            "harmonics": harmonics,
            "spectra": {w: fs.coefficients(w, 50) for w in fs.WAVES},
            "amplitude": np.abs(fs.coefficients(wave, n)),
            "mse": fs.mse(wave, n, grid_mse),
            "n": n,
            "n_compare": n_compare,
            "zoom": zoom,
        }
        self._cache[key] = result
        return result
