"""Analytic 1D wave model: travelling waves, superposition, standing modes.

The medium is linear, lossless and non-dispersive. All quantities are
evaluated in closed form with NumPy on a fixed grid.
"""

from __future__ import annotations

import math

import numpy as np

GRID_POINTS = 1001  # odd count so the grid holds x = 0.5 m, where the 2A crest sits
DOMAIN_LENGTH = 5.0
TIME_STEP = 0.01
STRING_LENGTH = 1.0  # with speed 2 m/s this gives a fundamental of 1 Hz, the teaching default
RESPONSE_WIDTH_FACTOR = 0.05


def x_grid(length: float = DOMAIN_LENGTH, n: int = GRID_POINTS) -> np.ndarray:
    """Return the fixed spatial grid from 0 to length."""
    return np.linspace(0.0, length, n)


class Engine:
    """Closed-form wave calculations used by all tabs."""

    def travelling(self, amplitude: float, wavelength: float, frequency: float,
                   phase_deg: float, x, t) -> np.ndarray:
        """Displacement y(x,t) = A sin(2 pi (x/lambda - f t) + phi).

        x and t may be scalars or arrays; they broadcast together.
        """
        x_arr = np.asarray(x, dtype=float)
        t_arr = np.asarray(t, dtype=float)
        phi = math.radians(phase_deg)
        arg = 2.0 * np.pi * (x_arr / wavelength - frequency * t_arr) + phi
        return amplitude * np.sin(arg)

    def speed(self, wavelength: float, frequency: float) -> float:
        """Wave speed v = f * lambda."""
        return float(frequency * wavelength)

    def period(self, frequency: float) -> float:
        """Period T = 1 / f."""
        return float(1.0 / frequency)

    def marked_point(self, params: dict, x0: float, t_grid) -> np.ndarray:
        """Vertical displacement of the point at x0 over the time grid."""
        return self.travelling(params["amplitude"], params["wavelength"],
                               params["frequency"], params.get("phase_deg", 0.0),
                               x0, t_grid)

    def two_wave_sum(self, wave1: dict, wave2: dict, x) -> tuple:
        """Return (y1, y2, y_sum) at time zero on the grid x."""
        y1 = self.travelling(wave1["amplitude"], wave1["wavelength"],
                             wave1["frequency"], wave1.get("phase_deg", 0.0),
                             x, 0.0)
        y2 = self.travelling(wave2["amplitude"], wave2["wavelength"],
                             wave2["frequency"], wave2.get("phase_deg", 0.0),
                             x, 0.0)
        return y1, y2, y1 + y2

    def particle_positions(self, params: dict, wave_type: str, x, t) -> np.ndarray:
        """Particle displacement mapping for the chosen wave type.

        transverse: the particle at x moves vertically; the plotted value is
        the vertical displacement y at each grid x.
        longitudinal: the particle is displaced along x by s = y, so the plotted
        position is x + s (a displacement analogy, not a pressure model).
        """
        x_arr = np.asarray(x, dtype=float)
        s = self.travelling(params["amplitude"], params["wavelength"],
                            params["frequency"], params.get("phase_deg", 0.0),
                            x_arr, t)
        if wave_type == "transverse":
            return s
        if wave_type == "longitudinal":
            return x_arr + s
        raise ValueError(f"unknown wave type: {wave_type!r}")

    def standing_modes(self, length: float, speed: float, n_max: int = 3):
        """Mode frequencies f_n = n v / (2L) and mode shapes sin(n pi x / L).

        Returns (freqs, shapes) where shapes is a list of arrays on the grid.
        """
        freqs = np.array([n * speed / (2.0 * length) for n in range(1, n_max + 1)])
        x = x_grid(length)
        shapes = [np.sin(n * np.pi * x / length) for n in range(1, n_max + 1)]
        return freqs, shapes

    def standing_pattern(self, frequency: float, amplitude: float,
                         length: float = STRING_LENGTH, speed: float = 2.0,
                         t: float = 0.0, n_max: int = 3) -> np.ndarray:
        """Displacement of the string at the nearest mode, time t.

        y = 2A sin(n pi x / L) cos(2 pi f_n t) for the mode closest to frequency.
        """
        freqs, _ = self.standing_modes(length, speed, n_max)
        idx = int(np.argmin(np.abs(freqs - frequency)))
        n = idx + 1
        f_n = freqs[idx]
        x = x_grid(length)
        return 2.0 * amplitude * np.sin(n * np.pi * x / length) * np.cos(2.0 * np.pi * f_n * t)

    def standing_response(self, frequency: float, amplitude: float,
                          length: float = STRING_LENGTH, speed: float = 2.0) -> float:
        """Response amplitude A / sqrt(1 + ((f - f_n)/w)^2) with w = 0.05 f_1.

        The width is a fixed teaching choice, not a measured damping value.
        """
        freqs, _ = self.standing_modes(length, speed, 3)
        f1 = freqs[0]
        width = RESPONSE_WIDTH_FACTOR * f1
        f_n = freqs[int(np.argmin(np.abs(freqs - frequency)))]
        return float(amplitude / math.sqrt(1.0 + ((frequency - f_n) / width) ** 2))

    def resonance_sweep(self, amplitude: float, f_min: float = 0.1, f_max: float = 3.0,
                        n: int = 400, length: float = STRING_LENGTH,
                        speed: float = 2.0):
        """Return (frequencies, responses) over a fixed sweep."""
        # Merge the exact mode frequencies into the grid so every resonance peak
        # reaches its full height; argmax then returns the first mode, f_1.
        modes, _ = self.standing_modes(length, speed, 3)
        modes = modes[(modes >= f_min) & (modes <= f_max)]
        freqs = np.unique(np.concatenate([np.linspace(f_min, f_max, n), modes]))
        resp = np.array([self.standing_response(f, amplitude, length, speed) for f in freqs])
        return freqs, resp

    def match_error(self, target_params: dict, my_params: dict, x) -> float:
        """RMS difference between target and learner waves at time zero."""
        yt = self.travelling(target_params["amplitude"], target_params["wavelength"],
                             target_params["frequency"], target_params.get("phase_deg", 0.0),
                             x, 0.0)
        ym = self.travelling(my_params["amplitude"], my_params["wavelength"],
                             my_params["frequency"], my_params.get("phase_deg", 0.0),
                             x, 0.0)
        return float(np.sqrt(np.mean((yt - ym) ** 2)))

    def generate(self, seed: int, settings: dict) -> list:
        """Seeded dataset rows (t, x, y1, y2, y_sum) for the grid.

        The seed picks a random time offset and a small phase jitter for wave 2
        so that test runs differ from the demo; the same seed is reproducible.
        """
        rng = np.random.default_rng(seed)
        x = x_grid()
        t = float(rng.uniform(0.0, 1.0))
        jitter = float(rng.uniform(0.0, 360.0))
        w1 = {"amplitude": settings["amplitude"], "wavelength": settings["wavelength"],
              "frequency": settings["frequency"], "phase_deg": 0.0}
        w2 = {"amplitude": settings.get("amplitude2", 0.7),
              "wavelength": settings.get("wavelength2", settings["wavelength"]),
              "frequency": settings.get("frequency2", settings["frequency"]),
              "phase_deg": jitter}
        y1 = self.travelling(w1["amplitude"], w1["wavelength"], w1["frequency"], 0.0, x, t)
        y2 = self.travelling(w2["amplitude"], w2["wavelength"], w2["frequency"],
                             w2["phase_deg"], x, t)
        rows = []
        for xi, a, b in zip(x, y1, y2):
            rows.append({"t": t, "x": float(xi), "y1": float(a), "y2": float(b),
                         "y_sum": float(a + b)})
        return rows
