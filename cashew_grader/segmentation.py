"""Kernel segmentation from scratch: background-distance + Otsu +
binary morphology + two-pass union-find connected components.

No OpenCV / scikit-image. Everything is NumPy + stdlib.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Component:
    label: int
    mask: np.ndarray          # boolean, full image size
    area: int
    centroid: tuple[float, float]  # (row, col)
    bbox: tuple[int, int, int, int]  # r0, r1, c0, c1 (exclusive ends)


def background_colour(image: np.ndarray) -> np.ndarray:
    """Median colour of the image border (tray surface)."""
    border = np.concatenate([
        image[0, :, :], image[-1, :, :], image[:, 0, :], image[:, -1, :],
    ]).astype(np.float64)
    return np.median(border, axis=0)


def colour_distance(image: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Euclidean RGB distance from the tray background colour."""
    diff = image.astype(np.float64) - bg[None, None, :]
    return np.sqrt((diff ** 2).sum(axis=2))


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold on a 1-D distribution (from scratch)."""
    hist, edges = np.histogram(values.ravel(), bins=bins)
    hist = hist.astype(np.float64)
    centres = 0.5 * (edges[:-1] + edges[1:])
    total = hist.sum()
    if total == 0:
        return float(edges[0])
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg
    mean_cum = np.cumsum(hist * centres)
    mean_total = mean_cum[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_bg = np.where(weight_bg > 0, mean_cum / np.maximum(weight_bg, 1), 0)
        mean_fg = np.where(weight_fg > 0,
                           (mean_total - mean_cum) / np.maximum(weight_fg, 1), 0)
        between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    between[~np.isfinite(between)] = -1
    return float(centres[int(np.argmax(between))])


def _shift(mask: np.ndarray, dr: int, dc: int) -> np.ndarray:
    out = np.zeros_like(mask)
    h, w = mask.shape
    r_src = slice(max(0, -dr), h - max(0, dr))
    r_dst = slice(max(0, dr), h - max(0, -dr))
    c_src = slice(max(0, -dc), w - max(0, dc))
    c_dst = slice(max(0, dc), w - max(0, -dc))
    out[r_dst, c_dst] = mask[r_src, c_src]
    return out


def erode(mask: np.ndarray) -> np.ndarray:
    """3x3 binary erosion."""
    out = mask.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            out &= _shift(mask, dr, dc)
    return out


def dilate(mask: np.ndarray) -> np.ndarray:
    """3x3 binary dilation."""
    out = np.zeros_like(mask)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            out |= _shift(mask, dr, dc)
    return out


def opening(mask: np.ndarray) -> np.ndarray:
    return dilate(erode(mask))


def closing(mask: np.ndarray) -> np.ndarray:
    return erode(dilate(mask))


class _UnionFind:
    def __init__(self):
        self.parent: list[int] = [0]  # label 0 unused

    def new(self) -> int:
        self.parent.append(len(self.parent))
        return len(self.parent) - 1

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Two-pass 8-connectivity labelling with union-find (from scratch).

    Returns (label image int32, number of components). Labels are
    compacted to 1..n.
    """
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    uf = _UnionFind()
    # First pass: only foreground pixels, neighbours already visited.
    rows, cols = np.nonzero(mask)
    fg = set(zip(rows.tolist(), cols.tolist()))
    for r, c in zip(rows.tolist(), cols.tolist()):
        neighbour_labels = []
        for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if (nr, nc) in fg and labels[nr, nc] > 0:
                neighbour_labels.append(int(labels[nr, nc]))
        if not neighbour_labels:
            labels[r, c] = uf.new()
        else:
            chosen = min(neighbour_labels)
            labels[r, c] = chosen
            for other in neighbour_labels:
                uf.union(chosen, other)
    # Second pass: resolve roots and compact.
    roots = {}
    out = np.zeros_like(labels)
    for r, c in zip(rows.tolist(), cols.tolist()):
        root = uf.find(int(labels[r, c]))
        if root not in roots:
            roots[root] = len(roots) + 1
        out[r, c] = roots[root]
    return out, len(roots)


def segment_kernels(image: np.ndarray, min_area: int = 120,
                    max_area: int = 4000) -> list[Component]:
    """Segment individual kernels from a tray image."""
    bg = background_colour(image)
    dist = colour_distance(image, bg)
    thresh = otsu_threshold(np.clip(dist, 0, 220))
    # Floor guards against Otsu collapsing when a tray is mostly empty;
    # ceiling guards against a threshold so high only pale kernels pass.
    thresh = float(np.clip(thresh, 30.0, 58.0))
    mask = dist > thresh
    mask = closing(opening(mask))  # opening kills grain; closing bridges dark roast patches / bore holes
    labels, n = connected_components(mask)
    components: list[Component] = []
    for lab in range(1, n + 1):
        comp_mask = labels == lab
        area = int(comp_mask.sum())
        if area < min_area or area > max_area:
            continue
        rows, cols = np.nonzero(comp_mask)
        components.append(Component(
            label=lab, mask=comp_mask, area=area,
            centroid=(float(rows.mean()), float(cols.mean())),
            bbox=(int(rows.min()), int(rows.max()) + 1,
                  int(cols.min()), int(cols.max()) + 1),
        ))
    components.sort(key=lambda c: (c.centroid[0], c.centroid[1]))
    return components
