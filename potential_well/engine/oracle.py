"""Independent finite-difference check used by the tests only.

Shares no functions with engine/well.py. Never imported by tabs.
"""

import numpy as np
from scipy.constants import hbar, electron_mass, electron_volt
from scipy.linalg import eigh_tridiagonal

HBAR2_OVER_2M = hbar**2 / (2.0 * electron_mass) / electron_volt * 1e18

# The box extends this far beyond the walls. Bound states decay by many
# e-folds over 10 nm for any energy above about 0.1 eV, so the Dirichlet
# truncation error is far below the 1e-3 eV tolerance.
BOX_MARGIN_NM = 10.0


CELLS_PER_HALF_WELL = 500


def fd_levels(V0, L):
    """Return (energies, psi_list, x) of the lowest bound states by finite differences.

    The grid is cell-centred, x = (j + 1/2) dx, so the walls at x = +-L/2 lie
    exactly midway between two nodes. A step placed on a node would shift the
    effective wall by half a cell and give a first-order error (about 1e-3 eV).
    """
    dx = (L / 2.0) / CELLS_PER_HALF_WELL
    n_side = int(np.ceil((L / 2.0 + BOX_MARGIN_NM) / dx))
    x = dx * (np.arange(-n_side, n_side) + 0.5)
    n_points = x.size
    V = np.where(np.abs(x) < L / 2.0, 0.0, V0)
    diag = 2.0 * HBAR2_OVER_2M / dx**2 + V
    off = -HBAR2_OVER_2M / dx**2 * np.ones(n_points - 1)
    w, v = eigh_tridiagonal(diag, off, select="v", select_range=(0.0, V0))
    keep = w < V0
    energies = w[keep]
    vecs = v[:, keep]
    psi = []
    for j in range(vecs.shape[1]):
        p = vecs[:, j]
        p = p / np.sqrt(np.trapezoid(p * p, x))
        if p[np.argmax(np.abs(p))] < 0:
            p = -p
        psi.append(p)
    return energies, psi, x
