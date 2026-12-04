"""Fast NumPy RGBA lookup-table colormaps for real-time spectrogram rendering."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray


def _build_lut(stops: Sequence[Tuple[float, int, int, int]]) -> NDArray[np.uint8]:
    """Interpolate RGB stops into a (256, 4) uint8 RGBA lookup table."""
    positions = np.array([s[0] for s in stops], dtype=np.float64)
    r = np.array([s[1] for s in stops], dtype=np.float64)
    g = np.array([s[2] for s in stops], dtype=np.float64)
    b = np.array([s[3] for s in stops], dtype=np.float64)

    x = np.linspace(0.0, 1.0, 256)
    lut = np.empty((256, 4), dtype=np.uint8)
    lut[:, 0] = np.clip(np.interp(x, positions, r), 0, 255).astype(np.uint8)
    lut[:, 1] = np.clip(np.interp(x, positions, g), 0, 255).astype(np.uint8)
    lut[:, 2] = np.clip(np.interp(x, positions, b), 0, 255).astype(np.uint8)
    lut[:, 3] = 255
    return lut


COLORMAPS: Dict[str, NDArray[np.uint8]] = {
    "Studio Cyan": _build_lut([
        (0.00, 14, 16, 19),
        (0.25, 16, 42, 56),
        (0.50, 0, 120, 118),
        (0.75, 45, 212, 191),
        (0.92, 165, 243, 252),
        (1.00, 255, 255, 255),
    ]),
    "Magma": _build_lut([
        (0.00, 4, 4, 12),
        (0.22, 44, 17, 95),
        (0.45, 114, 31, 129),
        (0.66, 182, 54, 121),
        (0.84, 241, 115, 93),
        (0.95, 254, 196, 136),
        (1.00, 252, 253, 191),
    ]),
    "Inferno": _build_lut([
        (0.00, 2, 2, 8),
        (0.25, 66, 10, 104),
        (0.50, 147, 38, 103),
        (0.72, 221, 81, 58),
        (0.88, 252, 165, 10),
        (1.00, 252, 255, 164),
    ]),
    "Viridis": _build_lut([
        (0.00, 18, 16, 36),
        (0.25, 59, 82, 139),
        (0.50, 33, 145, 140),
        (0.75, 94, 201, 98),
        (1.00, 253, 231, 37),
    ]),
    "Ice": _build_lut([
        (0.00, 10, 14, 20),
        (0.30, 20, 60, 110),
        (0.60, 56, 152, 220),
        (0.85, 160, 225, 250),
        (1.00, 255, 255, 255),
    ]),
    "Grayscale": _build_lut([
        (0.00, 12, 14, 17),
        (1.00, 250, 252, 255),
    ]),
    "Phase Cyclic": _build_lut([
        (0.00, 45, 212, 191),   # -pi Cyan
        (0.25, 96, 165, 250),   # -pi/2 Blue
        (0.50, 24, 28, 36),     # 0 Dark neutral
        (0.75, 245, 158, 11),   # +pi/2 Amber
        (1.00, 45, 212, 191),   # +pi Cyan (wraps seamlessly)
    ]),
}

COLORMAP_NAMES: Tuple[str, ...] = tuple(COLORMAPS.keys())


def map_matrix_to_rgba(
    values: NDArray[np.floating],
    vmin: float,
    vmax: float,
    colormap_name: str = "Studio Cyan",
    gamma: float = 1.0,
) -> NDArray[np.uint8]:
    """Map a 2D matrix ``(freq_bins, time_frames)`` to an RGBA ``uint8`` image.

    Row 0 of the returned image corresponds to the highest frequency (flipped
    vertically so it can be passed directly to ``QImage``).
    """
    lut = COLORMAPS.get(colormap_name, COLORMAPS["Studio Cyan"])
    span = max(1e-9, float(vmax) - float(vmin))
    norm = np.clip((values - float(vmin)) / span, 0.0, 1.0)
    if abs(float(gamma) - 1.0) > 1e-3:
        norm = np.power(norm, max(0.15, float(gamma)))
    indices = np.clip((norm * 255.0).astype(np.int32), 0, 255)
    # Flip vertically so high frequency is at the top of the image
    rgba = lut[indices[::-1, :]]
    return np.ascontiguousarray(rgba)


def map_dual_lr_to_rgba(
    left_values: NDArray[np.floating],
    right_values: NDArray[np.floating],
    vmin: float,
    vmax: float,
    gamma: float = 1.0,
) -> NDArray[np.uint8]:
    """Map Left (Cyan #2DD4BF) and Right (Amber #F59E0B) matrices into one RGBA image.

    Where Left and Right have equal energy the colors blend toward bright white,
    while frequency-split binaural pairs appear as crisp parallel cyan & amber tracks.
    """
    span = max(1e-9, float(vmax) - float(vmin))
    l_norm = np.clip((left_values - float(vmin)) / span, 0.0, 1.0)
    r_norm = np.clip((right_values - float(vmin)) / span, 0.0, 1.0)
    if abs(float(gamma) - 1.0) > 1e-3:
        g = max(0.15, float(gamma))
        l_norm = np.power(l_norm, g)
        r_norm = np.power(r_norm, g)

    l_f = l_norm[::-1, :]
    r_f = r_norm[::-1, :]

    # Base dark studio background (#0E1013) + additive Cyan (L) + Amber (R)
    r_ch = np.clip(14.0 + l_f * 45.0 + r_f * 245.0, 0.0, 255.0)
    g_ch = np.clip(16.0 + l_f * 212.0 + r_f * 158.0, 0.0, 255.0)
    b_ch = np.clip(19.0 + l_f * 191.0 + r_f * 35.0, 0.0, 255.0)

    h, w = l_f.shape
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = r_ch.astype(np.uint8)
    rgba[:, :, 1] = g_ch.astype(np.uint8)
    rgba[:, :, 2] = b_ch.astype(np.uint8)
    rgba[:, :, 3] = 255
    return np.ascontiguousarray(rgba)
