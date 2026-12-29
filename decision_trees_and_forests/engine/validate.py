"""Validation of user controls, shared by every tab."""


def check_controls(n_points, label_noise, max_depth, n_trees, inspected_tree):
    """Raise ValueError with a readable message for any out-of-range control.

    Returns None when all values are valid.
    """
    if not 30 <= int(n_points) <= 500:
        raise ValueError("Number of points must be between 30 and 500.")
    if not 0.0 <= float(label_noise) <= 0.4:
        raise ValueError("Label noise must be between 0.0 and 0.4.")
    if not 1 <= int(max_depth) <= 20:
        raise ValueError("Max depth must be between 1 and 20.")
    if not 1 <= int(n_trees) <= 200:
        raise ValueError("Number of trees must be between 1 and 200.")
    if not 0 <= int(inspected_tree) < int(n_trees):
        raise ValueError("Inspected tree must be between 0 and n_trees - 1.")
    return None
