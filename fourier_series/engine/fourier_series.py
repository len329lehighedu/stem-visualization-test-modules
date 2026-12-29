"""Closed-form Fourier series for square, triangular and sawtooth waves of period 2*pi.

All waves are odd, so a_n = 0 and only sine coefficients b_n are non-zero.
The partial sum S_N(x) = sum_{n=1}^N b_n sin(n x) is evaluated as a matrix
product in chunks of harmonics to bound memory.
"""
import numpy as np

WAVES = ("square", "triangular", "sawtooth")
N_MIN = 1
N_MAX = 1000
# Overshoot is measured from N=5 on: for smaller N the partial sum has no Gibbs peak next to the jump.
OVERSHOOT_N_VALUES = (5, 10, 20, 50, 100, 200, 500, 1000)
CHUNK = 100
# Limit of square and sawtooth just left of the jump at +pi (the side where the overshoot appears).
LEFT_PLATEAU = 1.0
# Minimum points in the zoom window next to the jump (the peak must be resolved).
ZOOM_MIN_POINTS = 2001


def _check_wave(wave):
    if wave not in WAVES:
        raise ValueError(f"Unknown wave '{wave}'; choose one of {WAVES}.")


def coefficients(wave, n_max):
    """Return b_n for n = 1..n_max (index 0 is n = 1).

    square:     b_n = 4/(pi n) for odd n, 0 for even n.
    sawtooth:   b_n = 2(-1)^(n+1)/(pi n).
    triangular: b_n = 8(-1)^((n-1)/2)/(pi^2 n^2) for odd n, 0 for even n.
    """
    _check_wave(wave)
    if n_max < 1:
        raise ValueError("n_max must be at least 1.")
    n = np.arange(1, n_max + 1, dtype=float)
    odd = (np.arange(1, n_max + 1) % 2 == 1)
    if wave == "square":
        b = np.where(odd, 4.0 / (np.pi * n), 0.0)
    elif wave == "sawtooth":
        b = 2.0 * (-1.0) ** (n + 1) / (np.pi * n)
    else:
        # cos(pi (n-1)/2) equals (-1)^((n-1)/2) for odd n and avoids NaN from a negative base to a half power.
        sign = np.cos(np.pi * (n - 1) / 2)
        b = np.where(odd, 8.0 * sign / (np.pi ** 2 * n ** 2), 0.0)
    return b


def _wrap(x):
    """Map x to [-pi, pi); the jump of square and sawtooth sits at -pi (same point as +pi)."""
    return np.mod(x + np.pi, 2 * np.pi) - np.pi


def _tri(y):
    """Triangular wave on wrapped values y in [-pi, pi]: 2|y|/pi up to pi/2, then back to 0 at +-pi."""
    a = np.abs(y)
    return np.sign(y) * np.where(a <= np.pi / 2, 2.0 * a / np.pi, 2.0 - 2.0 * a / np.pi)


def target(wave, x):
    """Ideal wave values with period 2*pi. At the square and sawtooth jumps the value is the midpoint 0."""
    _check_wave(wave)
    y = _wrap(np.asarray(x, dtype=float))
    at_pi = np.isclose(np.abs(y), np.pi, atol=1e-12)
    if wave == "square":
        # Sign of the wrapped value, so rounding noise of sin(pi) does not flip the sign.
        out = np.sign(y)
        return np.where(at_pi | np.isclose(y, 0.0, atol=1e-12), 0.0, out)
    if wave == "sawtooth":
        return np.where(at_pi, 0.0, y / np.pi)
    # Triangular: continuous and odd.
    return _tri(y)


def partial_sum(wave, n, x):
    """Partial sum S_N(x) = sum_{k=1}^N b_k sin(k x), computed in chunks."""
    _check_wave(wave)
    n = int(n)
    if not (N_MIN <= n <= N_MAX):
        raise ValueError(f"N must be an integer between {N_MIN} and {N_MAX}.")
    x = np.asarray(x, dtype=float)
    b = coefficients(wave, n)
    total = np.zeros_like(x, dtype=float)
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        k = np.arange(start + 1, stop + 1, dtype=float)
        total += np.sin(np.outer(x.ravel(), k)) @ b[start:stop]
    return total.reshape(x.shape)


def jump_size(wave):
    """Size of the jump (2 for square and sawtooth; 0 for triangular)."""
    _check_wave(wave)
    return 0.0 if wave == "triangular" else 2.0


def max_overshoot(wave, n, zoom_grid_step_max=None):
    """Overshoot of S_N above the plateau next to the jump at +pi.

    Returns a dict with:
      'fraction': peak height above the plateau value divided by the full jump size,
      'peak_position': distance from the jump to the first maximum,
      'peak_width': same distance (width of the peak measured from the jump),
      'continuous': True for triangular (overshoot readout is 0).
    The zoom grid step is at most 1/(20 N) so the Gibbs peak is resolved.
    """
    _check_wave(wave)
    n = int(n)
    if wave == "triangular":
        return {"fraction": 0.0, "peak_position": 0.0, "peak_width": 0.0, "continuous": True}
    if zoom_grid_step_max is None:
        zoom_grid_step_max = 1.0 / (20.0 * n)
    # Window on the left of the jump, where square and sawtooth partial sums rise above the plateau +1.
    # The first Gibbs peak sits at about pi/(N+1) from the jump; the window reaches 4 pi / N.
    half = min(4.0 * np.pi / n, 1.0)
    count = max(int(np.ceil(half / zoom_grid_step_max)) + 1, ZOOM_MIN_POINTS)
    xs = np.linspace(np.pi - half, np.pi, count)
    s = partial_sum(wave, n, xs)
    idx = int(np.argmax(s))
    fraction = (float(s[idx]) - LEFT_PLATEAU) / jump_size(wave)
    peak_pos = float(np.pi - xs[idx])
    return {"fraction": float(fraction), "peak_position": peak_pos, "peak_width": peak_pos,
            "continuous": False}


def overshoot_table(wave, n_values=OVERSHOOT_N_VALUES):
    """Overshoot fraction and peak width for each N in n_values."""
    _check_wave(wave)
    rows = []
    for n in n_values:
        r = max_overshoot(wave, n)
        rows.append({"n": int(n), "fraction": r["fraction"], "peak_width": r["peak_width"]})
    return {"n": [r["n"] for r in rows],
            "fraction": [r["fraction"] for r in rows],
            "peak_width": [r["peak_width"] for r in rows]}


def mse(wave, n, grid):
    """Mean of (target - S_N)^2 over grid points."""
    grid = np.asarray(grid, dtype=float)
    diff = target(wave, grid) - partial_sum(wave, n, grid)
    return float(np.mean(diff ** 2))
