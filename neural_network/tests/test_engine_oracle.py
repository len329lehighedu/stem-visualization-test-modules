"""AC1: forward and loss oracle, gradient check, easy case, reproduction, monotone loss."""
import unittest

import numpy as np
from scipy.special import expit

from engine import data, network
from engine.train import TrainRun, train_chunk


def _moons(n=200, noise=0.1, H=6, seed=42):
    ds = data.make_dataset("moons", noise, n, 0.5, seed=seed)
    return ds, TrainRun(ds, H, 0.3, 1500, seed=seed)


class TestEngineOracle(unittest.TestCase):
    def test_tc_eng_01_forward_and_bce_match_reference(self):
        """AC1: forward probabilities and BCE match an independent scipy reference to 1e-9."""
        ds = data.make_dataset("moons", 0.1, 60, 0.5, seed=7)
        X = ds["x_train"][:50]
        y = ds["y_train"][:50]
        params = network.init_params(5, seed=7)
        _, p = network.forward(params, X)
        ref = np.zeros(len(X))
        for i, x in enumerate(X):
            h = np.tanh(x @ params["W"] + params["b"])
            ref[i] = expit(h @ params["v"] + params["c"])
        self.assertLess(np.max(np.abs(p - ref)), 1e-9)
        loss_ref = 0.0
        for pi, yi in zip(ref, y):
            loss_ref += -(yi * np.log(pi) + (1 - yi) * np.log(1 - pi))
        loss_ref /= len(y)
        self.assertLess(abs(network.bce_loss(p, y) - loss_ref), 1e-9)

    def test_tc_eng_02_gradient_matches_finite_difference(self):
        """AC1: analytic gradient matches central finite differences on H=3."""
        ds = data.make_dataset("moons", 0.2, 40, 0.5, seed=3)
        X, y = ds["x_train"], ds["y_train"]
        params = network.init_params(3, seed=3)
        g = network.gradients(params, X, y)
        eps = 1e-5
        worst = 0.0
        for key in ("W", "b", "v"):
            arr = params[key]
            flat = arr.reshape(-1)
            for k in range(flat.size):
                orig = flat[k]
                flat[k] = orig + eps
                lp = network.bce_loss(network.forward(params, X)[1], y)
                flat[k] = orig - eps
                lm = network.bce_loss(network.forward(params, X)[1], y)
                flat[k] = orig
                num = (lp - lm) / (2 * eps)
                ana = g[key].reshape(-1)[k]
                rel = abs(num - ana) / max(abs(num), abs(ana), 1e-12)
                worst = max(worst, rel)
        num_c = []
        for sign in (1, -1):
            params["c"] += sign * eps
            num_c.append(network.bce_loss(network.forward(params, X)[1], y))
            params["c"] -= sign * eps
        num = (num_c[0] - num_c[1]) / (2 * eps)
        rel = abs(num - g["c"]) / max(abs(num), abs(g["c"]), 1e-12)
        worst = max(worst, rel)
        self.assertLess(worst, 1e-5)

    def test_tc_eng_03_seed_reproduction_is_bit_identical(self):
        """AC1: the same seed gives an identical loss history."""
        ds1, _ = _moons(n=100, H=4, seed=42)
        ds2, _ = _moons(n=100, H=4, seed=42)
        r1 = train_chunk(TrainRun(ds1, 4, 0.3, 200, seed=42), 200)
        r2 = train_chunk(TrainRun(ds2, 4, 0.3, 200, seed=42), 200)
        self.assertEqual(r1.history["train_loss"], r2.history["train_loss"])
        self.assertEqual(r1.history["val_loss"], r2.history["val_loss"])

    def test_tc_eng_04_training_loss_non_increasing_at_small_lr(self):
        """AC1: training loss is non-increasing at lr 0.05 within 1e-9."""
        ds, _ = _moons(n=120, H=4, seed=5)
        run = TrainRun(ds, 4, 0.05, 400, seed=5)
        train_chunk(run, 400)
        losses = np.asarray(run.history["train_loss"])
        self.assertTrue(np.all(np.diff(losses) <= 1e-9))

    def test_tc_eng_05_zero_weights_give_half_and_ln2(self):
        """AC1: all-zero weights give output 0.5 everywhere and loss ln2 without error."""
        X = np.random.default_rng(0).normal(size=(30, 2))
        y = np.array([0, 1] * 15)
        params = {"W": np.zeros((2, 3)), "b": np.zeros(3), "v": np.zeros(3), "c": 0.0}
        _, p = network.forward(params, X)
        self.assertTrue(np.allclose(p, 0.5))
        self.assertAlmostEqual(network.bce_loss(p, y), np.log(2.0), places=12)

    def test_tc_eng_06_blobs_one_neuron_reaches_95_percent(self):
        """AC1: blobs noise 0.1 with H=1 reaches at least 95% validation accuracy."""
        ds = data.make_dataset("blobs", 0.1, 200, 0.5, seed=42)
        run = train_chunk(TrainRun(ds, 1, 0.3, 1500, seed=42), 1500)
        self.assertGreaterEqual(run.history["val_acc"][-1], 0.95)

    def test_tc_eng_07_circles_flexibility(self):
        """AC1, AC7: circles H=1 stays below 75%, H=6 exceeds 85% at noise 0.1."""
        ds = data.make_dataset("circles", 0.1, 200, 0.5, seed=42)
        low = train_chunk(TrainRun(ds, 1, 0.3, 1500, seed=42), 1500)
        high = train_chunk(TrainRun(ds, 6, 0.3, 1500, seed=42), 1500)
        self.assertLess(low.history["val_acc"][-1], 0.75)
        self.assertGreater(high.history["val_acc"][-1], 0.85)

    def test_tc_eng_08_standardization_uses_training_split_only(self):
        """AC1: training mean and sd do not depend on validation points."""
        ds = data.make_dataset("moons", 0.2, 100, 0.5, seed=42)
        train_raw_mean = ds["mean"]
        recomputed = np.mean(ds["x_train"] * ds["sd"] + train_raw_mean, axis=0)
        self.assertTrue(np.allclose(recomputed, train_raw_mean))
        self.assertTrue(np.allclose(ds["x_train"].mean(axis=0), 0.0, atol=1e-9))

    def test_tc_eng_09_data_finite_and_both_classes(self):
        """AC1: no NaN or inf, both classes in both splits, for all datasets at extremes."""
        for name in data.DATASETS:
            for noise in (0.0, 0.6):
                for n in (40, 400):
                    ds = data.make_dataset(name, noise, n, 0.5, seed=42)
                    self.assertTrue(np.all(np.isfinite(ds["x_train"])))
                    self.assertTrue(np.all(np.isfinite(ds["x_val"])))
                    self.assertEqual(len(np.unique(ds["y_train"])), 2)
                    self.assertEqual(len(np.unique(ds["y_val"])), 2)

    def test_tc_s1_easy_case_accuracy_and_loss_drop(self):
        """AC1 oracle 3: moons noise 0.1, n=200, H=6, 1500 epochs reach 0.90 accuracy and loss below 60%."""
        ds, run = _moons(n=200, noise=0.1, H=6, seed=42)
        initial = run.history["train_loss"][0]
        train_chunk(run, 1500)
        self.assertGreaterEqual(run.history["val_acc"][-1], 0.90)
        self.assertLess(run.history["train_loss"][-1], 0.6 * initial)

    def test_tc_s4_accuracy_at_best_not_below_epoch_zero(self):
        """AC1: validation accuracy at the best epoch is not below epoch 0 on the easy case."""
        from engine.train import best_epoch
        ds, run = _moons(n=200, noise=0.1, H=6, seed=42)
        acc0 = run.history["val_acc"][0]
        train_chunk(run, 1500)
        b = best_epoch(run)
        self.assertGreaterEqual(run.history["val_acc"][b], acc0)


if __name__ == "__main__":
    unittest.main()
