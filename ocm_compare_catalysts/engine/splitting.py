"""Seeded hold-out split: row-shuffled or grouped by catalyst Name."""
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

SPLIT_MODES = ("random", "by_catalyst")


def grouped_split(frame, features, target, test_fraction, seed, split="random"):
    """Split the frame into train and test.

    split='random' shuffles rows (the default). split='by_catalyst' keeps all
    experiments of one catalyst Name on one side, so the test set holds unseen
    catalysts. Returns a dict with X_train, X_test, y_train, y_test, n_test and
    group counts.
    """
    if split not in SPLIT_MODES:
        raise ValueError(f"Unknown split '{split}'.")
    if split == "by_catalyst":
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
        train_idx, test_idx = next(splitter.split(frame, groups=frame["Name"].values))
    else:
        splitter = ShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
        train_idx, test_idx = next(splitter.split(frame))
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("The split produced an empty train or test set.")
    train = frame.iloc[train_idx]
    test = frame.iloc[test_idx]
    return {
        "X_train": train[features].values,
        "X_test": test[features].values,
        "y_train": train[target].values,
        "y_test": test[target].values,
        "n_test": int(len(test_idx)),
        "n_train": int(len(train_idx)),
        "n_groups_train": int(train["Name"].nunique()),
        "n_groups_test": int(test["Name"].nunique()),
        "train_names": set(train["Name"]),
        "test_names": set(test["Name"]),
    }
