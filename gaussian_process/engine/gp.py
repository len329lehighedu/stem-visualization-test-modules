"""Exact Gaussian process regression with a squared-exponential kernel.

Inputs are rescaled to u in [0, 1] and rates are standardised with the observed
data, so the prior is mean 0 and variance 1 in standardised units. Hyperparameters
are fixed by the learner and never fitted automatically.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

T_MIN, T_MAX = 280.0, 400.0
T_SPAN = T_MAX - T_MIN
PLOT_MIN, PLOT_MAX = 260.0, 420.0
GRID_N = 400
JITTER = 1e-8


def temp_to_u(temps):
    """Map temperatures in K to u in [0, 1] over 280-400 K."""
    return (np.asarray(temps, dtype=float) - T_MIN) / T_SPAN


def u_to_temp(u):
    """Map u back to temperatures in K."""
    return T_MIN + T_SPAN * np.asarray(u, dtype=float)


def grid_u():
    """Return the 400-point grid over the allowed range in u units."""
    return np.linspace(0.0, 1.0, GRID_N)


def grid_temps():
    """Return the 400-point grid in K over the allowed range."""
    return u_to_temp(grid_u())


def standardise(temps, rates):
    """Rescale inputs and standardise rates with the observed data.

    Returns (u, y, mean, sd). With no data the prior mean 0 and sd 1 are used, so
    the prior is unchanged when there is nothing to standardise against.
    """
    temps = np.asarray(temps, dtype=float).ravel()
    rates = np.asarray(rates, dtype=float).ravel()
    u = temp_to_u(temps)
    if rates.size == 0:
        return u, rates, 0.0, 1.0
    mean = float(np.mean(rates))
    sd = float(np.std(rates))
    if not np.isfinite(sd) or sd <= 0.0:
        sd = 1.0
    y = (rates - mean) / sd
    return u, y, mean, sd


def kernel(a, b, length_scale_K):
    """Squared-exponential kernel with variance 1 and length scale in K.

    The length scale is converted to u units (l = l_K / 120) so that the kernel
    works on the rescaled input.
    """
    length = float(length_scale_K) / T_SPAN
    a = np.asarray(a, dtype=float).reshape(-1, 1)
    b = np.asarray(b, dtype=float).reshape(1, -1)
    return np.exp(-((a - b) ** 2) / (2.0 * length ** 2))


def _noise_var(noise_sd_standardised):
    """Noise variance in standardised units."""
    return float(noise_sd_standardised) ** 2


def posterior(u_train, y_train, u_grid, length_scale_K, noise_sd_standardised):
    """Posterior mean, sd and full covariance on the grid.

    The noise is added to the training diagonal only. The Cholesky of the training
    matrix uses a small jitter for numerical safety. With no training data the
    prior (mean 0, cov k) is returned.
    """
    u_train = np.asarray(u_train, dtype=float).ravel()
    y_train = np.asarray(y_train, dtype=float).ravel()
    u_grid = np.asarray(u_grid, dtype=float).ravel()
    k_grid = kernel(u_grid, u_grid, length_scale_K)
    if u_train.size == 0:
        return np.zeros(u_grid.size), np.sqrt(np.clip(np.diag(k_grid), 0.0, None)), k_grid
    k_tt = kernel(u_train, u_train, length_scale_K)
    k_tt = k_tt + (_noise_var(noise_sd_standardised) + JITTER) * np.eye(u_train.size)
    chol = cho_factor(k_tt, lower=True)
    k_star = kernel(u_train, u_grid, length_scale_K)
    alpha = cho_solve(chol, y_train)
    mean = k_star.T @ alpha
    v = cho_solve(chol, k_star)
    cov = k_grid - k_star.T @ v
    cov = 0.5 * (cov + cov.T)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return mean, sd, cov


def draw(mean, cov, n_draws, seed):
    """Draw posterior curves as mean + chol(cov + 1e-8 I) z, reproducible by seed."""
    rng = np.random.default_rng(int(seed))
    n_grid = np.asarray(mean).size
    chol = np.linalg.cholesky(np.asarray(cov) + JITTER * np.eye(n_grid))
    z = rng.standard_normal((int(n_draws), n_grid))
    return np.asarray(mean)[None, :] + z @ chol.T


def suggest(u_train, u_grid, length_scale_K, noise_sd_standardised):
    """Temperature of the largest posterior sd on the grid, in K."""
    _, sd, _ = posterior(u_train, np.zeros(np.size(u_train)), u_grid,
                         length_scale_K, noise_sd_standardised)
    return float(u_to_temp(np.asarray(u_grid)[int(np.argmax(sd))]))


def sd_after(u_train, u_grid, u_new, length_scale_K, noise_sd_standardised):
    """Posterior sd on the grid if a measurement were added at u_new.

    Depends only on inputs (not on rate values), so a dummy target is used.
    """
    u_train = np.asarray(u_train, dtype=float).ravel()
    u_all = np.concatenate([u_train, [float(u_new)]])
    y_dummy = np.zeros(u_all.size)
    _, sd, _ = posterior(u_all, y_dummy, u_grid, length_scale_K, noise_sd_standardised)
    return sd


def extrapolation_zone(measured_T):
    """Parts of 260-420 K outside [min measured T, max measured T].

    Returns (low_K, high_K) as the bounds of the grey zones; each is a (start, end)
    pair, and an empty measured set gives the whole plotted range.
    """
    measured = np.asarray(measured_T, dtype=float).ravel()
    if measured.size == 0:
        return (PLOT_MIN, PLOT_MAX), (PLOT_MIN, PLOT_MAX)
    low, high = float(np.min(measured)), float(np.max(measured))
    return (PLOT_MIN, low), (high, PLOT_MAX)
