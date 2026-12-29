"""AC5 scientific oracle: time vs random sample rollout error on Van der Pol, plus noise-free recovery."""
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from engine import systems
from engine.model import Engine
from engine.library import build_library
from engine.stlsq import stlsq
from engine.metrics import coefficient_error

VDP_TRUE = {"x1": {"x2": 1.0}, "x2": {"x1": -1.0, "x2": 1.0, "x1^2 x2": -1.0}}
SEEDS = list(range(20))


def _vdp_rhs(t, x):
    return [x[1], -x[0] + x[1] - x[0] ** 2 * x[1]]


def _oracle_split(n, kind, seed, frac=0.7, L=20):
    """Independent index construction with plain numpy (not the module splitter)."""
    n_train = int(round(frac * n))
    rng = np.random.default_rng(seed)
    if kind == "time":
        return np.arange(n_train), np.arange(n_train, n)
    if kind == "random_sample":
        perm = rng.permutation(n)
        tr = np.sort(perm[:n_train])
        va = np.setdiff1d(np.arange(n), tr)
        return tr, va
    starts = np.arange(0, n, L)
    order = rng.permutation(len(starts))
    tr_list, count = [], 0
    for b in order:
        if count >= n_train:
            break
        a = starts[b]
        z = min(a + L, n)
        tr_list.append(np.arange(a, z))
        count += z - a
    tr = np.sort(np.concatenate(tr_list))
    va = np.setdiff1d(np.arange(n), tr)
    return tr, va


def _runs(idx):
    if idx.size == 0:
        return []
    br = np.flatnonzero(np.diff(idx) != 1)
    st = np.concatenate(([0], br + 1))
    sp = np.concatenate((br + 1, [idx.size]))
    return [(int(idx[a]), int(idx[b - 1]) + 1) for a, b in zip(st, sp)]


def _oracle_rollout_rmse(Xi, names, Y, t, va_idx):
    sq, cnt = 0.0, 0
    for a, b in _runs(va_idx):
        if b - a < 2:
            continue
        def rhs(tt, x):
            feats = np.array([1.0 if nm == "1" else _eval(nm, x) for nm in names])
            return feats @ Xi
        sol = solve_ivp(rhs, (t[a], t[b - 1]), Y[a], t_eval=t[a:b], rtol=1e-8, atol=1e-10)
        if not sol.success or sol.y.shape[1] != b - a:
            return float("nan")
        pred = sol.y.T
        sq += float(np.sum((Y[a:b] - pred) ** 2))
        cnt += pred.size
    return float(np.sqrt(sq / cnt)) if cnt else float("nan")


def _eval(name, x):
    val = 1.0
    for tok in name.split(" "):
        if "^" in tok:
            v, p = tok.split("^")
            val *= x[0 if v == "x1" else 1] ** int(p)
        else:
            val *= x[0 if tok == "x1" else 1]
    return val


class TestAC5Oracle(unittest.TestCase):
    def test_t_splits_oracle_ac5_leakage_rate(self):
        """AC5: time rollout RMSE >= random sample in at least 80% of 20 seeds; median ratio >= 1."""
        ratios, wins = [], 0
        for seed in SEEDS:
            t, clean, observed = systems.generate_trajectory("van_der_pol", 0.01, seed)
            Y = observed
            dt = float(np.median(np.diff(t)))
            Xc = Y
            from engine.derivatives import estimate_derivatives
            dfull, sl = estimate_derivatives(Xc, dt, "central")
            usable = np.arange(sl.start, sl.stop)
            Xu = Xc[usable]
            Theta, names = build_library(Xu, 3, False, names=["x1", "x2"])
            errs = {}
            for kind in ("time", "random_sample"):
                tr, va = _oracle_split(t.size, kind, seed)
                trm = np.isin(usable, tr)
                Xi, _ = stlsq(Theta[trm], dfull[trm], 0.1, 1e-6)
                errs[kind] = _oracle_rollout_rmse(Xi, names, Y, t, va)
            if np.isfinite(errs["time"]) and np.isfinite(errs["random_sample"]) and errs["random_sample"] > 0:
                ratios.append(errs["time"] / errs["random_sample"])
                if errs["time"] >= errs["random_sample"]:
                    wins += 1
        self.assertGreaterEqual(wins / len(SEEDS), 0.8, "time >= random in only %d of 20 seeds" % wins)
        self.assertGreaterEqual(float(np.median(ratios)), 1.0)

    def test_t_splits_oracle_noise_free_support(self):
        """Noise-free: all three splits recover the Van der Pol support with <=5% coefficient error."""
        t, clean, observed = systems.generate_trajectory("van_der_pol", 0.0, 0)
        for st in ("time", "random_sample", "random_block"):
            run = Engine().fit(dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"],
                                    source="built-in"),
                               dict(system="van_der_pol", noise_sd=0.0, seed=0, train_fraction=0.7,
                                    poly_degree=3, use_fourier=False, threshold=0.1, ridge_alpha=1e-6,
                                    derivative_method="central", split_type=st, block_length=20))
            errs, support_ok = coefficient_error(run, VDP_TRUE)
            self.assertTrue(support_ok, st)
            self.assertTrue(np.all(errs <= 0.05), st)


if __name__ == "__main__":
    unittest.main()
