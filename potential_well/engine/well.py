"""Semi-analytic bound states of a 1D symmetric finite square well.

Energies are measured from the well bottom. With u = kL/2 and
u0 = (L/2) sqrt(2 m V0)/hbar, even states solve u tan u = sqrt(u0^2 - u^2)
and odd states solve -u cot u = sqrt(u0^2 - u^2). Each root is found by
brentq on the branch interval, which avoids the poles of tan and cot.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.constants import hbar, electron_mass, electron_volt
from scipy.optimize import brentq

# hbar^2 / (2 m_e) in eV nm^2. Computed from scipy.constants; the literature
# value 0.0380998 eV nm^2 is checked in the tests.
HBAR2_OVER_2M = hbar**2 / (2.0 * electron_mass) / electron_volt * 1e18

ROOT_TOLERANCE = 1e-14


@dataclass
class WellSolution:
    """Bound states of one well.

    u_n are the dimensionless roots, energies are in eV above the bottom,
    parity is +1 for even and -1 for odd states.
    """

    V0: float
    L: float
    u0: float
    N: int
    u: np.ndarray = field(default_factory=lambda: np.zeros(0))
    energies: np.ndarray = field(default_factory=lambda: np.zeros(0))
    parity: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    def kappa(self, E):
        """Decay constant outside the well for energy E (1/nm): kappa^2 = 2m(V0-E)/hbar^2."""
        return math.sqrt(max((self.V0 - E) / HBAR2_OVER_2M, 0.0))


class Engine:
    """Stateless solver for the finite square well."""

    # ---------------------------------------------------------------- basics
    @staticmethod
    def u0_of(V0, L):
        """Dimensionless well strength u0 = (L/2) sqrt(2 m V0)/hbar."""
        return (L / 2.0) * math.sqrt(V0 / HBAR2_OVER_2M)

    @staticmethod
    def count_states(u0):
        """Number of bound states N = ceil(2 u0 / pi), at least one."""
        return max(1, int(math.ceil(2.0 * u0 / math.pi)))

    # ----------------------------------------------------------- root finding
    @staticmethod
    def _even_residual(u, u0):
        return u * math.tan(u) - math.sqrt(max(u0 * u0 - u * u, 0.0))

    @staticmethod
    def _odd_residual(u, u0):
        return -u / math.tan(u) - math.sqrt(max(u0 * u0 - u * u, 0.0))

    def _roots_in_branch(self, u0):
        """Return a list of (u, parity) for all bound states, sorted by u."""
        roots = []
        j = 0
        while True:
            lo = j * math.pi / 2.0
            if lo >= u0:
                break
            hi = min((j + 1) * math.pi / 2.0, u0)
            # Stay strictly inside the interval to keep away from poles.
            a = lo + 1e-12 * max(1.0, lo)
            b = hi - 1e-12 * max(1.0, hi)
            if b <= a:
                j += 1
                continue
            if j % 2 == 0:
                # Even: u tan u on [j pi/2, (j+1) pi/2], root where it
                # meets sqrt(u0^2 - u^2).
                f = self._even_residual
                parity = 1
            else:
                f = self._odd_residual
                parity = -1
            fa = f(a, u0)
            fb = f(b, u0)
            if fa == 0.0:
                roots.append((a, parity))
            elif fa * fb < 0.0:
                root = brentq(
                    f, a, b, args=(u0,), xtol=ROOT_TOLERANCE, rtol=4 * np.finfo(float).eps,
                    maxiter=500,
                )
                roots.append((root, parity))
            j += 1
        roots.sort(key=lambda item: item[0])
        return roots

    # ----------------------------------------------------------- public API
    def solve(self, V0, L):
        """Solve for all bound states of a well of depth V0 (eV) and width L (nm)."""
        V0 = float(V0)
        L = float(L)
        if not (math.isfinite(V0) and V0 > 0):
            raise ValueError("Well depth V0 must be finite and greater than zero")
        if not (math.isfinite(L) and L > 0):
            raise ValueError("Well width L must be finite and greater than zero")
        u0 = self.u0_of(V0, L)
        N = self.count_states(u0)
        roots = self._roots_in_branch(u0)
        if len(roots) != N:
            raise RuntimeError(
                f"Found {len(roots)} bound states, expected {N}; check the inputs"
            )
        u = np.array([r[0] for r in roots])
        parity = np.array([r[1] for r in roots], dtype=int)
        # E = V0 - hbar^2 kappa^2/2m; with k = 2u/L the energy above the bottom
        # is E = hbar^2 (2u/L)^2 / (2m).
        energies = HBAR2_OVER_2M * (2.0 * u / L) ** 2
        return WellSolution(V0=V0, L=L, u0=u0, N=N, u=u, energies=energies,
                            parity=parity)

    @staticmethod
    def _check_state(solution, n):
        if not (1 <= n <= solution.N):
            raise ValueError(f"State n must be between 1 and {solution.N}")

    @staticmethod
    def _k_and_kappa(solution, E):
        """Inside wave number k = sqrt(2mE)/hbar and outside decay constant kappa (1/nm)."""
        k = math.sqrt(max(E, 0.0) / HBAR2_OVER_2M)
        return k, solution.kappa(E)

    @staticmethod
    def _norm(solution, n, half, k, kappa):
        """Integral over the real line of the unnormalized |psi_n|^2.

        Inside, |x| <= half: integral of cos^2(kx) (even) or sin^2(kx) (odd),
        which is h +- sin(2kh)/(2k). Outside, both tails together give
        2 * A^2 / (2 kappa) = A^2 / kappa, with A the value at the wall.
        """
        even = solution.parity[n - 1] == 1
        sin_term = math.sin(2.0 * k * half) / (2.0 * k) if k > 0 else 0.0
        if even:
            inside = half + sin_term
            A = math.cos(k * half)
        else:
            inside = half - sin_term
            A = math.sin(k * half)
        return inside + A * A / kappa

    def wavefunction(self, solution, n, x):
        """Normalized psi_n(x) in nm^-1/2 on the grid x (nm), continuous at the walls."""
        self._check_state(solution, n)
        x = np.asarray(x, dtype=float)
        E = solution.energies[n - 1]
        k, kappa = self._k_and_kappa(solution, E)
        half = solution.L / 2.0
        even = solution.parity[n - 1] == 1
        # Matching at x = L/2: the inside value sets the outside amplitude A.
        A = math.cos(k * half) if even else math.sin(k * half)
        inside = np.abs(x) <= half
        psi = np.empty_like(x)
        psi[inside] = np.cos(k * x[inside]) if even else np.sin(k * x[inside])
        outside_x = x[~inside]
        decay = A * np.exp(-kappa * (np.abs(outside_x) - half))
        psi[~inside] = decay if even else np.sign(outside_x) * decay
        return psi / math.sqrt(self._norm(solution, n, half, k, kappa))

    def outside_probability(self, solution, n):
        """Analytic probability of finding the particle outside the well, P_out = |C|^2/kappa."""
        self._check_state(solution, n)
        E = solution.energies[n - 1]
        k, kappa = self._k_and_kappa(solution, E)
        half = solution.L / 2.0
        even = solution.parity[n - 1] == 1
        A = math.cos(k * half) if even else math.sin(k * half)
        total = self._norm(solution, n, half, k, kappa)
        return (A * A / kappa) / total

    def penetration_depth(self, V0, L, E):
        """Penetration depth delta = hbar / sqrt(2 m (V0 - E)) in nm."""
        V0 = float(V0)
        E = float(E)
        if V0 - E <= 0:
            raise ValueError("Energy must lie below the well top V0")
        return math.sqrt(HBAR2_OVER_2M / (V0 - E))

    def penetration_curve(self, V0, L, n_points=400):
        """Continuous delta(E) over (0, V0) plus the level markers E_n and delta at each level."""
        solution = self.solve(V0, L)
        E = np.linspace(V0 * 1e-4, V0 * (1 - 1e-4), int(n_points))
        delta = np.sqrt(HBAR2_OVER_2M / (V0 - E))
        level_delta = np.sqrt(HBAR2_OVER_2M / (V0 - solution.energies))
        return E, delta, solution.energies, level_delta

    def infinite_energies(self, L, n_max=3):
        """Infinite-well energies E_n = n^2 h^2/(8 m L^2) in eV."""
        n = np.arange(1, int(n_max) + 1)
        return HBAR2_OVER_2M * (np.pi * n / L) ** 2

    def graphical_branches(self, V0, L, n_points=600):
        """Branch data for the graphical view: tan u, -cot u and sqrt(u0^2 - u^2)."""
        u0 = self.u0_of(float(V0), float(L))
        u = np.linspace(1e-3, max(u0, 1e-3), int(n_points))
        with np.errstate(divide="ignore", invalid="ignore"):
            tan_branch = np.tan(u)
            neg_cot = -1.0 / np.tan(u)
        circle = np.sqrt(np.maximum(u0 * u0 - u * u, 0.0))
        # Mask the poles so the plot does not draw vertical jumps.
        tan_branch = np.where(np.abs(tan_branch) > 20, np.nan, tan_branch)
        neg_cot = np.where(np.abs(neg_cot) > 20, np.nan, neg_cot)
        return {"u": u, "tan": tan_branch, "neg_cot": neg_cot, "circle": circle, "u0": u0}

    def ratio_vs_depth(self, L, depths, n_max=3):
        """E_n / E_n(infinite) for each depth; rows are depths, columns are n."""
        depths = np.asarray(depths, dtype=float)
        inf = self.infinite_energies(L, n_max)
        out = np.full((depths.size, int(n_max)), np.nan)
        for i, V0 in enumerate(depths):
            solution = self.solve(float(V0), float(L))
            m = min(int(n_max), solution.N)
            out[i, :m] = solution.energies[:m] / inf[:m]
        return out
