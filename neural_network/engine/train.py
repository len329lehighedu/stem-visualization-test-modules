"""Full-batch gradient descent with a recorded history per epoch."""
import numpy as np

from engine import network

MAX_EPOCHS = 3000


class TrainRun:
    """One training run: parameters, dataset, configuration and per-epoch history."""

    def __init__(self, dataset, n_hidden, learning_rate, max_epochs, seed=42):
        if max_epochs > MAX_EPOCHS:
            raise ValueError(f"Max epochs cannot exceed {MAX_EPOCHS}.")
        self.dataset = dataset
        self.config = {"n_hidden": int(n_hidden), "learning_rate": float(learning_rate),
                       "max_epochs": int(max_epochs), "seed": int(seed)}
        self.params = network.init_params(int(n_hidden), seed)
        self.epoch = 0
        self.history = {k: [] for k in ("epoch", "train_loss", "val_loss", "train_acc", "val_acc")}
        self._record()

    def _record(self):
        d = self.dataset
        _, p_tr = network.forward(self.params, d["x_train"])
        _, p_va = network.forward(self.params, d["x_val"])
        self.history["epoch"].append(self.epoch)
        self.history["train_loss"].append(network.bce_loss(p_tr, d["y_train"]))
        self.history["val_loss"].append(network.bce_loss(p_va, d["y_val"]))
        self.history["train_acc"].append(network.accuracy(p_tr, d["y_train"]))
        self.history["val_acc"].append(network.accuracy(p_va, d["y_val"]))

    @property
    def done(self):
        return self.epoch >= self.config["max_epochs"]


def train_chunk(run, n_epochs):
    """Run up to n_epochs gradient steps, never beyond max_epochs; record each epoch."""
    d = run.dataset
    lr = run.config["learning_rate"]
    steps = min(int(n_epochs), run.config["max_epochs"] - run.epoch)
    for _ in range(max(steps, 0)):
        g = network.gradients(run.params, d["x_train"], d["y_train"])
        for key in ("W", "b", "v"):
            run.params[key] = run.params[key] - lr * g[key]
        run.params["c"] = run.params["c"] - lr * g["c"]
        run.epoch += 1
        run._record()
    return run


def best_epoch(run):
    """Index (epoch) of the minimum validation loss; the earliest one on ties."""
    return int(np.argmin(np.asarray(run.history["val_loss"])))
