"""Hand-written one-hidden-layer network: tanh hidden layer, sigmoid output, BCE loss."""
import numpy as np

EPS = 1e-12


def init_params(H, seed):
    """Small random init: hidden weights normal sd 0.5, zero biases and output bias."""
    rng = np.random.default_rng(seed)
    return {"W": rng.normal(0.0, 0.5, size=(2, H)),
            "b": np.zeros(H),
            "v": rng.normal(0.0, 0.5, size=H),
            "c": 0.0}


def sigmoid(z):
    """Numerically stable logistic function."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def forward(params, X):
    """Return hidden activations (N x H) and output probabilities (N)."""
    h = np.tanh(X @ params["W"] + params["b"])
    p = sigmoid(h @ params["v"] + params["c"])
    return h, p


def bce_loss(p, y):
    """Mean binary cross-entropy."""
    p = np.clip(p, EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def gradients(params, X, y):
    """Analytic gradients of the mean BCE with respect to every parameter."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = X.shape[0]
    h, p = forward(params, X)
    d_out = (p - y) / n
    gv = h.T @ d_out
    gc = float(np.sum(d_out))
    d_hidden = np.outer(d_out, params["v"]) * (1.0 - h ** 2)
    gW = X.T @ d_hidden
    gb = d_hidden.sum(axis=0)
    return {"W": gW, "b": gb, "v": gv, "c": gc}


def accuracy(p, y):
    """Fraction of points where the thresholded probability equals the label."""
    return float(np.mean((np.asarray(p) >= 0.5).astype(int) == np.asarray(y)))
