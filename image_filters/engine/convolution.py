"""Deterministic 3x3 cross-correlation with border handling and output scaling.

The kernel is applied without flipping: out[r,c] = sum_{i,j} K[i+1,j+1] * P[r+i,c+j].
This matches the worked sum shown to the learner.
"""

import numpy as np

from engine.check_input import check_image, check_kernel
from engine.presets import starting_picture

BORDER_MODES = ("zero", "copy_edge", "skip")
SCALING_MODES = ("clip", "rescale")
SIZE = 16


def _pad(image, border_mode):
    """Pad the image by one pixel on each side according to the border mode."""
    if border_mode == "zero":
        return np.pad(image, 1, mode="constant", constant_values=0.0)
    if border_mode in ("copy_edge", "skip"):
        # skip uses edge padding internally; border outputs are masked to NaN later.
        return np.pad(image, 1, mode="edge")
    raise ValueError(f"Unknown border mode: {border_mode!r}")


def correlate3x3(image, kernel, border_mode="zero"):
    """Apply the 3x3 kernel by padded slices; return raw float64 values.

    In skip mode the 60 border output cells are NaN and the interior 14x14
    values are computed without any padding influence.
    """
    img = check_image(image)
    ker = check_kernel(kernel)
    if border_mode not in BORDER_MODES:
        raise ValueError(f"Unknown border mode: {border_mode!r}")
    padded = _pad(img, border_mode)
    out = np.zeros((SIZE, SIZE), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            # Slice aligned so that out[r,c] uses P[r+i-1, c+j-1].
            out += ker[i, j] * padded[i:i + SIZE, j:j + SIZE]
    if border_mode == "skip":
        out[0, :] = np.nan
        out[-1, :] = np.nan
        out[:, 0] = np.nan
        out[:, -1] = np.nan
    return out


def loop_reference(image, kernel, border_mode="zero"):
    """Explicit per-pixel loops; internal cross-check only."""
    img = check_image(image)
    ker = check_kernel(kernel)
    if border_mode not in BORDER_MODES:
        raise ValueError(f"Unknown border mode: {border_mode!r}")
    out = np.full((SIZE, SIZE), np.nan, dtype=np.float64)
    for r in range(SIZE):
        for c in range(SIZE):
            if border_mode == "skip" and (r in (0, SIZE - 1) or c in (0, SIZE - 1)):
                continue
            total = 0.0
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    total += ker[i + 1, j + 1] * _sample(img, r + i, c + j, border_mode)
            out[r, c] = total
    return out


def _sample(img, r, c, border_mode):
    """Read a pixel with the border rule of the mode."""
    if 0 <= r < SIZE and 0 <= c < SIZE:
        return float(img[r, c])
    if border_mode == "zero":
        return 0.0
    # copy_edge and skip (skip never reaches here for computed cells).
    rr = min(max(r, 0), SIZE - 1)
    cc = min(max(c, 0), SIZE - 1)
    return float(img[rr, cc])


def output_scaling(raw, mode="clip"):
    """Map raw values to 0..255 for display. NaN is preserved.

    clip: np.clip(raw, 0, 255).
    rescale: (raw - min) / (max - min) * 255 over finite values; if max equals
    min it falls back to clipping so no division by zero occurs.
    """
    arr = np.asarray(raw, dtype=np.float64)
    if mode == "clip":
        return np.clip(arr, 0.0, 255.0)
    if mode != "rescale":
        raise ValueError(f"Unknown scaling mode: {mode!r}")
    finite = np.isfinite(arr)
    if not finite.any():
        return np.clip(arr, 0.0, 255.0)
    lo = float(arr[finite].min())
    hi = float(arr[finite].max())
    if hi == lo:
        return np.clip(arr, 0.0, 255.0)
    out = (arr - lo) / (hi - lo) * 255.0
    return out


def worked_sum(image, kernel, border_mode, r, c):
    """Return the 3x3 input patch, the nine products and their sum for cell (r,c).

    The patch uses the same border rule as correlate3x3, so the sum equals the
    raw output at (r,c).
    """
    img = check_image(image)
    ker = check_kernel(kernel)
    if border_mode not in BORDER_MODES:
        raise ValueError(f"Unknown border mode: {border_mode!r}")
    if not (0 <= r < SIZE and 0 <= c < SIZE):
        raise ValueError("Output cell must lie in 0..15.")
    if border_mode == "skip" and (r in (0, SIZE - 1) or c in (0, SIZE - 1)):
        raise ValueError("Border cell is not computed in skip mode.")
    patch = np.zeros((3, 3), dtype=np.float64)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            patch[i + 1, j + 1] = _sample(img, r + i, c + j, border_mode)
    products = ker * patch
    total = float(products.sum())
    return patch, products, total


def step_mask(k):
    """Boolean 16x16 mask with the first k cells in raster order True."""
    k = int(k)
    if not 0 <= k <= SIZE * SIZE:
        raise ValueError("Step must lie in 0..256.")
    flat = np.zeros(SIZE * SIZE, dtype=bool)
    flat[:k] = True
    return flat.reshape(SIZE, SIZE)


def kernel_sum_note(total):
    """Readable brightness message for a kernel sum."""
    total = float(total)
    if abs(total - 1.0) < 1e-12:
        return f"Sum {total:g}: keeps overall brightness."
    if abs(total) < 1e-12:
        return "Sum 0: flat areas go dark; only edges stay bright."
    if total > 1.0:
        return f"Sum {total:g}: above 1, the picture brightens and flat areas saturate to white."
    if total < 0:
        return f"Sum {total:g}: negative, the picture darkens and inverts."
    return f"Sum {total:g}: below 1, the picture darkens."


class Engine:
    """Stateless facade over the convolution functions."""

    SIZE = SIZE

    def starting_picture(self):
        return starting_picture()

    def correlate(self, image, kernel, border_mode="zero"):
        return correlate3x3(image, kernel, border_mode)

    def scaled(self, raw, mode="clip"):
        return output_scaling(raw, mode)

    def worked_sum(self, image, kernel, border_mode, r, c):
        return worked_sum(image, kernel, border_mode, r, c)

    def step_mask(self, k):
        return step_mask(k)

    def kernel_sum_note(self, total):
        return kernel_sum_note(total)
