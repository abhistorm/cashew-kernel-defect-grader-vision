"""Per-kernel feature extraction (shape, colour, texture, holes).

Colour features include both raw means and illumination-robust
colour relative to the tray background per channel
(rel_r = mean_R / bg_R). Because the background is lit by the same
lamp, those ratios cancel gain and tint, which is what gives the
grader lighting-shift robustness. Raw chromaticity is deliberately
excluded: it shifts with lamp tint and the MLP would lean on it., so the grader has a chance under lighting shift.
"""
from __future__ import annotations

import numpy as np

from .segmentation import Component, background_colour, erode

FEATURE_NAMES = [
    "area", "perimeter", "compactness", "extent", "aspect_ratio",
    "eccentricity", "major_axis", "minor_axis",
    "rel_r", "rel_g", "rel_b", "rel_luma",
    "rel_r_minus_g", "rel_g_minus_b", "rel_saturation",
    "std_luma_rel", "dark_fraction", "very_dark_fraction",
    "hole_fraction", "texture_grad_rel", "luma_p10_rel", "luma_p90_rel",
    "luma_cv", "red_blue_ratio", "edge_roughness",
]


def _filled_fraction(mask: np.ndarray, bbox) -> float:
    """Fraction of the scanline-filled silhouette not covered by mask.

    A pixel counts as 'filled' if it lies between mask pixels on both
    its row and its column (cheap convex-ish fill). Enclosed insect
    bore holes show up here; the crescent's concave bite mostly does
    not, because bite pixels fail the column test.
    """
    r0, r1, c0, c1 = bbox
    sub = mask[r0:r1, c0:c1]
    if sub.size == 0 or not sub.any():
        return 0.0
    row_fill = np.zeros_like(sub)
    for i in range(sub.shape[0]):
        cols = np.nonzero(sub[i])[0]
        if cols.size:
            row_fill[i, cols.min():cols.max() + 1] = True
    col_fill = np.zeros_like(sub)
    for j in range(sub.shape[1]):
        rows = np.nonzero(sub[:, j])[0]
        if rows.size:
            col_fill[rows.min():rows.max() + 1, j] = True
    filled = row_fill & col_fill
    holes = filled & ~sub
    denom = max(int(filled.sum()), 1)
    return float(holes.sum() / denom)


def extract_features(image: np.ndarray, comp: Component,
                     bg: np.ndarray | None = None,
                     grad: np.ndarray | None = None) -> np.ndarray:
    if bg is None:
        bg = background_colour(image)
    mask = comp.mask
    pixels = image[mask].astype(np.float64)
    area = float(comp.area)
    perimeter = float((mask & ~erode(mask)).sum())
    r0, r1, c0, c1 = comp.bbox
    bh, bw = max(r1 - r0, 1), max(c1 - c0, 1)
    extent = area / float(bh * bw)
    aspect = max(bh, bw) / float(min(bh, bw))
    compactness = (perimeter ** 2) / max(4.0 * np.pi * area, 1.0)

    rows, cols = np.nonzero(mask)
    centred = np.stack([rows - rows.mean(), cols - cols.mean()], axis=1).astype(np.float64)
    cov = (centred.T @ centred) / max(len(rows), 1)
    eig = np.linalg.eigvalsh(cov)[::-1]
    eig = np.maximum(eig, 0.0)
    major = 4.0 * np.sqrt(eig[0]) if eig[0] > 0 else 0.0
    minor = 4.0 * np.sqrt(eig[1]) if eig[1] > 0 else 0.0
    eccentricity = float(np.sqrt(1.0 - eig[1] / eig[0])) if eig[0] > 0 else 0.0

    mean_rgb = pixels.mean(axis=0)
    luma = pixels @ np.array([0.299, 0.587, 0.114])
    rel_rgb = mean_rgb / np.maximum(bg, 1.0)
    bg_luma = float(bg @ np.array([0.299, 0.587, 0.114]))

    if grad is None:
        grey = image.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
        gy, gx = np.gradient(grey)
        grad = np.sqrt(gx ** 2 + gy ** 2)
    texture = float(grad[mask].mean())

    values = [
        area, perimeter, compactness, extent, aspect,
        eccentricity, major, minor,
        float(mean_rgb[0] / max(bg[0], 1.0)),
        float(mean_rgb[1] / max(bg[1], 1.0)),
        float(mean_rgb[2] / max(bg[2], 1.0)),
        float(luma.mean() / max(bg_luma, 1.0)),
        float(rel_rgb[0] - rel_rgb[1]), float(rel_rgb[1] - rel_rgb[2]),
        float((rel_rgb.max() - rel_rgb.min()) / max(rel_rgb.mean(), 1e-6)),
        float(luma.std() / max(bg_luma, 1.0)),
        float((luma < 0.55 * max(luma.mean(), 1)).mean()),
        float((luma < 0.42 * max(luma.mean(), 1)).mean()),
        _filled_fraction(mask, comp.bbox),
        texture / max(bg_luma, 1.0),
        float(np.percentile(luma, 10) / max(bg_luma, 1.0)),
        float(np.percentile(luma, 90) / max(bg_luma, 1.0)),
        float(luma.std() / max(luma.mean(), 1.0)),
        float(mean_rgb[0] / max(mean_rgb[2], 1.0)),
        perimeter / max(np.sqrt(area), 1.0),
    ]
    return np.array(values, dtype=np.float64)


def feature_dict(values: np.ndarray) -> dict[str, float]:
    return {name: float(values[i]) for i, name in enumerate(FEATURE_NAMES)}
