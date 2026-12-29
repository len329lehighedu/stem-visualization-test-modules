"""Documented kernel presets and the built-in starting picture."""

import numpy as np

PRESETS = {
    "blur": np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16.0,
    "sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64),
    "edge": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64),
}

DEFAULT_PRESET = "blur"


def preset_kernel(name):
    """Return a copy of the named preset kernel."""
    if name not in PRESETS:
        raise ValueError(f"Unknown preset: {name!r}")
    return PRESETS[name].copy()


def find_preset(kernel):
    """Return the preset name whose values equal the kernel, else 'custom'."""
    arr = np.asarray(kernel, dtype=np.float64).reshape(3, 3)
    for name, ref in PRESETS.items():
        if np.array_equal(arr, ref):
            return name
    return "custom"


def starting_picture():
    """Built-in 16x16 binary shape: filled square with a diagonal line."""
    img = np.zeros((16, 16), dtype=np.float64)
    img[3:9, 3:9] = 255.0
    for k in range(16):
        img[k, k] = 255.0
    return img
