"""Hidden Arrhenius truth and seeded noisy measurements."""
import numpy as np

R_GAS = 8.314
EA = 50000.0
T_MIN, T_MAX = 280.0, 400.0
RATE_LO, RATE_HI = 0.05, 3.0
NOISE_FRACTION = 0.03
BASE_SEED = 42

_RAW_LO = np.exp(-EA / (R_GAS * T_MIN))
_RAW_HI = np.exp(-EA / (R_GAS * T_MAX))
_A = (RATE_HI - RATE_LO) / (_RAW_HI - _RAW_LO)
_B = RATE_LO - _A * _RAW_LO


def true_rate(T):
    """Hidden Arrhenius rate r(T)=A*exp(-Ea/(R*T)) scaled to about 0.05-3 over 280-400 K."""
    T = np.asarray(T, dtype=float)
    return _A * np.exp(-EA / (R_GAS * T)) + _B


def measure(T, count, seed=BASE_SEED):
    """Noisy measurement at temperature T.

    Seed 42 is used for the initial points (count below the starting number is
    handled by the caller passing BASE_SEED); later points use a seed derived from
    BASE_SEED and the measurement count, so runs are reproducible.
    """
    rng = np.random.default_rng(int(seed) + 1000 * int(count))
    sd = NOISE_FRACTION * (RATE_HI - RATE_LO)
    return float(true_rate(T) + rng.normal(0.0, sd))


def initial_temperatures():
    """Five starting temperatures spread over the allowed range."""
    return np.linspace(300.0, 380.0, 5)


def initial_data():
    """Return (temperatures, rates) for the 5 starting measurements with seed 42."""
    temps = initial_temperatures()
    rates = np.array([measure(T, i, BASE_SEED) for i, T in enumerate(temps)])
    return temps, rates


def seeded_points(n, seed=BASE_SEED):
    """n evenly spaced noisy points on the truth with a given seed (used by tests)."""
    temps = np.linspace(T_MIN, T_MAX, n)
    rng = np.random.default_rng(int(seed))
    sd = NOISE_FRACTION * (RATE_HI - RATE_LO)
    rates = true_rate(temps) + rng.normal(0.0, sd, size=n)
    return temps, rates
