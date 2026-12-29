"""Grid maps of the output probability, each hidden neuron and the p=0.5 contour."""
import numpy as np
from engine import network


def grid_maps(params, bounds=(-1.5, 1.5), n=100):
    """Evaluate the network on an n x n grid over the standardized plane.

    Returns a dict with axis values, output probability grid (n x n),
    neuron activation grids (H x n x n) and the points of the p=0.5 contour.
    """
    lo, hi = bounds
    axis = np.linspace(lo, hi, n)
    xx, yy = np.meshgrid(axis, axis)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    h, p = network.forward(params, pts)
    prob = p.reshape(n, n)
    neurons = h.T.reshape(-1, n, n)
    contour = _contour_points(axis, prob)
    return {"axis": axis, "prob": prob, "neurons": neurons, "contour": contour}


def _contour_points(axis, prob):
    """Approximate the p=0.5 level set by linear interpolation along grid edges."""
    xs, ys = [], []
    n = len(axis)
    d = prob - 0.5
    for i in range(n - 1):
        for j in range(n):
            if d[i, j] * d[i + 1, j] < 0:
                t = d[i, j] / (d[i, j] - d[i + 1, j])
                xs.append(axis[i] + t * (axis[i + 1] - axis[i]))
                ys.append(axis[j])
    for i in range(n):
        for j in range(n - 1):
            if d[i, j] * d[i, j + 1] < 0:
                t = d[i, j] / (d[i, j] - d[i, j + 1])
                xs.append(axis[i])
                ys.append(axis[j] + t * (axis[j + 1] - axis[j]))
    return {"x": np.array(xs), "y": np.array(ys)}
