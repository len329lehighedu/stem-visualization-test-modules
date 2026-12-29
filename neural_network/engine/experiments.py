"""Fixed overfit scenario used by the exercise tab."""
from engine import data
from engine.train import TrainRun, train_chunk

OVERFIT = {"name": "moons", "noise_sd": 0.4, "n_points": 60, "train_fraction": 0.5,
           "n_hidden": 25, "learning_rate": 0.3, "max_epochs": 3000}


def overfit_scenario(seed=42):
    """Run the fixed overfit configuration to completion and return the finished run."""
    cfg = OVERFIT
    ds = data.make_dataset(cfg["name"], cfg["noise_sd"], cfg["n_points"],
                           cfg["train_fraction"], seed=seed)
    run = TrainRun(ds, cfg["n_hidden"], cfg["learning_rate"], cfg["max_epochs"], seed=seed)
    return train_chunk(run, cfg["max_epochs"])
