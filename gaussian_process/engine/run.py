"""Session state: measurements, budget and the cached GP fit for the current settings."""
import numpy as np

from engine import checks, gp, simulate

OVERFIT_PRESET = (5.0, 0.005)
DEFAULT_LENGTH = 30.0
DEFAULT_NOISE = 0.1


class Session:
    """Holds the measurement list and the fit; stored under storage['run'] by tabs."""

    def __init__(self):
        temps, rates = simulate.initial_data()
        self.temps = list(map(float, temps))
        self.rates = list(map(float, rates))
        self.n_initial = len(self.temps)

    def budget_left(self):
        """Measurements left before the budget of 15 is used up."""
        return checks.MAX_MEASUREMENTS - len(self.temps)

    def add_measurement(self, T):
        """Add a noisy measurement at a validated temperature.

        Each call draws fresh noise: the seed is derived from the measurement
        count, so a repeated temperature gives a different value.
        Raises ValueError when the budget of 15 measurements is used up.
        """
        T = checks.validate_temperature(T)
        if len(self.temps) >= checks.MAX_MEASUREMENTS:
            raise ValueError("The budget of 15 measurements is used up.")
        count = len(self.temps)
        rate = simulate.measure(T, count, simulate.BASE_SEED)
        self.temps.append(T)
        self.rates.append(rate)

    def _standardised(self):
        """Standardised training inputs and targets for the current data."""
        return gp.standardise(np.array(self.temps), np.array(self.rates))

    def fit(self, length_scale, noise_sd):
        """Posterior mean, sd, band, suggestion and extrapolation zone for the settings.

        The posterior is computed in standardised units and rescaled to rate units,
        so the mean passes through the data and the band has rate-sized width.
        The sd is clipped at 0 so the plot never shows negative uncertainty.
        """
        length, noise = checks.validate_settings(length_scale, noise_sd)
        u, y, mean_r, sd_r = self._standardised()
        noise_std = noise / sd_r
        u_grid = gp.grid_u()
        mean, sd, cov = gp.posterior(u, y, u_grid, length, noise_std)
        mean_rate = mean * sd_r + mean_r
        sd_rate = np.clip(sd, 0.0, None) * sd_r
        cov_rate = cov * sd_r ** 2
        suggest_T = gp.suggest(u, u_grid, length, noise_std)
        low_zone, high_zone = gp.extrapolation_zone(self.temps)
        return {
            "temperature": gp.grid_temps(),
            "mean": mean_rate,
            "sd": sd_rate,
            "cov": cov_rate,
            "lower": mean_rate - 2.0 * sd_rate,
            "upper": mean_rate + 2.0 * sd_rate,
            "suggested": suggest_T,
            "zone_low": low_zone,
            "zone_high": high_zone,
            "length_scale": length,
            "noise_sd": noise,
            "u": u,
            "y": y,
            "sd_r": sd_r,
            "mean_r": mean_r,
        }

    def sd_after_selected(self, T, length_scale, noise_sd):
        """Grid sd (rate units) if a trial measurement were added at T."""
        length, noise = checks.validate_settings(length_scale, noise_sd)
        T = checks.validate_temperature(T)
        u, _, _, sd_r = self._standardised()
        noise_std = noise / sd_r
        sd = gp.sd_after(u, gp.grid_u(), float(gp.temp_to_u(T)), length, noise_std)
        return np.clip(sd, 0.0, None) * sd_r

    def draw(self, n_draws, seed, length_scale, noise_sd):
        """Sample curves in rate units from the grid posterior, reproducible by seed."""
        length, noise = checks.validate_settings(length_scale, noise_sd)
        u, y, mean_r, sd_r = self._standardised()
        noise_std = noise / sd_r
        mean, _, cov = gp.posterior(u, y, gp.grid_u(), length, noise_std)
        curves = gp.draw(mean, cov, int(n_draws), seed)
        return curves * sd_r + mean_r
