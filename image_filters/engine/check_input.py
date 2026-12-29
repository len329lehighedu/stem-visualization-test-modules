"""Validation of the drawn image and of kernel text, shared by all tabs."""

import numpy as np

KERNEL_LIMIT = 20.0


def check_image(image):
    """Return a float64 16x16 array with values in {0, 255}; raise otherwise."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.shape != (16, 16):
        raise ValueError("Picture must be exactly 16x16.")
    if not np.all((arr == 0.0) | (arr == 255.0)):
        raise ValueError("Picture values must be 0 (black) or 255 (white).")
    return arr


def check_kernel(kernel):
    """Return a float64 3x3 array of finite values within -20..20; raise otherwise."""
    arr = np.asarray(kernel, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError("Kernel must have nine numbers (3x3).")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Kernel entries must be finite numbers.")
    if np.any(np.abs(arr) > KERNEL_LIMIT):
        raise ValueError("Kernel entries must lie in -20..20.")
    return arr


def parse_kernel(text):
    """Parse nine comma-separated numbers (row-major) into a 3x3 array.

    Raises ValueError with a readable message for wrong count, non-numeric
    text, NaN or inf, or values outside -20..20.
    """
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 9 or any(p == "" for p in parts):
        raise ValueError("Enter exactly nine numbers separated by commas.")
    values = []
    for p in parts:
        try:
            value = float(p)
        except ValueError:
            raise ValueError(f"'{p}' is not a number.") from None
        if not np.isfinite(value):
            raise ValueError("Kernel entries must be finite (no NaN or inf).")
        if abs(value) > KERNEL_LIMIT:
            raise ValueError("Kernel entries must lie in -20..20.")
        values.append(value)
    return np.array(values, dtype=np.float64).reshape(3, 3)
