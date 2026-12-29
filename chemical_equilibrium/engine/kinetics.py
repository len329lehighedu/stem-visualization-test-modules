"""Time course after a stress: simple mass-action relaxation to K(T).

Rate law: dc_i/dt = nu_i * (kf * prod(reactant c^|nu|) - kr * prod(product c^nu)),
with kr = kf / K. Integrated with the stiff Radau solver.
"""

import numpy as np
from scipy.integrate import solve_ivp

from engine.reactions import get_reaction

CATALYST_FACTOR = 10.0
N_OUT = 400
# Long enough that the slowest case (H2 + I2) is settled to better than 1e-6 by the end,
# so the plain and catalysed runs end at the same levels.
HORIZON = 120.0  # model seconds
N_FINE = 20001  # dense samples for t99, so the catalyst ratio is not limited by the output grid
KICK = 1.5  # standard change used for t99 of a state that is already settled


def simulate_course(name: str, post_conc: dict, k_eq: float, catalyst: bool) -> dict:
    """Integrate the relaxation from post_conc and return the time course.

    Returns t (N_OUT points, t[0] = 0), c_<species> arrays, final levels, t99 and t99_basis.
    t99 is the time to get within 1 % of the final levels. If the state is already settled,
    t99 is the settling time after a standard +50 % change of all species, so the time scale
    of the reaction (and the catalyst's speed-up) is still defined.
    """
    rec = get_reaction(name)
    species = list(rec["nu"].keys())
    kf = rec["kf_base"] * (CATALYST_FACTOR if catalyst else 1.0)
    kr = kf / k_eq
    y0 = np.array([max(post_conc.get(sp, 0.0), 0.0) for sp in species])

    sol = _solve(rec, y0, kf, kr)
    u = np.linspace(0.0, 1.0, N_OUT)
    t_out = HORIZON * u ** 2  # dense near t = 0, where the jump is, and sparse later
    y_out = np.maximum(sol.sol(t_out), 0.0)
    final_vec = np.maximum(sol.y[:, -1], 0.0)
    final = {sp: float(final_vec[i]) for i, sp in enumerate(species)}

    t_fine = np.linspace(0.0, HORIZON, N_FINE)
    t99 = time_to_within(t_fine, np.maximum(sol.sol(t_fine), 0.0), final, species, 0.01)
    basis = "run"
    if t99 == 0.0:
        kicked = _solve(rec, y0 * KICK, kf, kr)
        kicked_final = np.maximum(kicked.y[:, -1], 0.0)
        kicked_levels = {sp: float(kicked_final[i]) for i, sp in enumerate(species)}
        t99 = time_to_within(t_fine, np.maximum(kicked.sol(t_fine), 0.0), kicked_levels,
                             species, 0.01)
        basis = "reference"

    result = {"t": t_out}
    for i, sp in enumerate(species):
        result[f"c_{sp}"] = y_out[i]
    result["final"] = final
    result["t99"] = t99
    result["t99_basis"] = basis
    result["start"] = {sp: float(y0[i]) for i, sp in enumerate(species)}
    return result


def _solve(rec: dict, y0: np.ndarray, kf: float, kr: float):
    """Integrate the mass-action rate law from y0 over the horizon, with dense output."""
    nu = np.array([rec["nu"][sp] for sp in rec["nu"]], dtype=float)
    reactant_idx = [i for i, v in enumerate(nu) if v < 0]
    product_idx = [i for i, v in enumerate(nu) if v > 0]

    def rhs(_t, y):
        c = np.maximum(y, 0.0)
        fwd = kf
        for i in reactant_idx:
            fwd *= c[i] ** (-nu[i])
        bwd = kr
        for i in product_idx:
            bwd *= c[i] ** nu[i]
        return nu * (fwd - bwd)

    sol = solve_ivp(rhs, (0.0, HORIZON), y0, method="Radau", dense_output=True,
                    rtol=1e-8, atol=1e-12)
    if not sol.success:
        raise RuntimeError(f"Kinetics solver failed: {sol.message}")
    return sol


def time_to_within(t: np.ndarray, y: np.ndarray, final: dict, species: list,
                   tol: float) -> float:
    """First time at which every species is within tol (relative) of its final value."""
    ok = np.ones(len(t), dtype=bool)
    for i, sp in enumerate(species):
        f = final[sp]
        scale = max(abs(f), 1e-12)
        ok &= np.abs(y[i] - f) <= tol * scale
    idx = np.argmax(ok) if ok.any() else len(t) - 1
    return float(t[idx])
