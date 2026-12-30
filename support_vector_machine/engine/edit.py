"""Point edits: add, move, reset and change reporting for the Boundary tab."""
import numpy as np

from engine.check_input import check_capacity, validate_points
from engine.data import CLIP, generate
from engine.model import Engine


def add_point(split, x1, x2, label):
    """Return a new split with a training point appended; raise at the 300-point cap."""
    check_capacity(len(split["label"]))
    arr = validate_points([(x1, x2, label)])
    x = np.vstack([split["x"], np.clip(arr[:, :2], -CLIP, CLIP)])
    y = np.concatenate([split["label"], arr[:, 2].astype(int)])
    new_index = len(y) - 1
    train = np.concatenate([split["train"], [new_index]])
    return {"x": x, "label": y, "train": np.sort(train), "test": split["test"].copy()}


def move_point(split, index, x1, x2):
    """Return a new split with point index moved (clipped to [-4, 4]); role kept."""
    arr = validate_points([(x1, x2, split["label"][index])])
    x = split["x"].copy()
    x[index] = np.clip(arr[0, :2], -CLIP, CLIP)
    return {"x": x, "label": split["label"].copy(), "train": split["train"].copy(),
            "test": split["test"].copy()}


def reset_split(settings, seed=0):
    """Regenerate data and stratified split from settings, discarding edits.

    settings: dict with dataset, noise_sd, test_fraction.
    """
    data = generate(settings["dataset"], settings["noise_sd"], seed=seed)
    return Engine().make_split(data, settings["test_fraction"], seed=seed)


def report_change(before, after, moved_index):
    """Compare two fit results; report w/b/support changes and margin entry for the moved point."""
    w_changed = False
    b_changed = False
    if before.get("w") is not None and after.get("w") is not None:
        w_changed = bool(np.max(np.abs(before["w"] - after["w"])) > 1e-6)
    b_changed = bool(abs(before["b"] - after["b"]) > 1e-6)
    support_set_changed = set(map(int, before["support_indices"])) != set(
        map(int, after["support_indices"]))
    entered_margin = False
    if moved_index is not None:
        # The moved point is inside the margin when y * f <= 1 after the move.
        f = float(after["f_all"][moved_index])
        entered_margin = bool(float(after["y_all"][moved_index]) * f <= 1)
    return {"w_changed": w_changed, "b_changed": b_changed,
            "support_set_changed": support_set_changed,
            "entered_margin": entered_margin}
