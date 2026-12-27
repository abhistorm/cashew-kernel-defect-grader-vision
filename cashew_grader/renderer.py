"""Procedural synthetic cashew-kernel tray renderer.

Every image is generated from scratch with NumPy. No photographs, no
external data. Kernels are crescent (kidney) shapes: an ellipse with an
offset elliptical bite removed. Each grade modifies shape, colour and
texture in a physically motivated way:

- whole_white     : full crescent, pale cream, smooth
- scorched        : full crescent, browned with darker roast patches
- shrivelled      : smaller, wavy edge, wrinkled stripes, duller
- split_broken    : roughly half a crescent with a pale flat cut face
- insect_damaged  : full crescent with dark bore holes / tunnels

Trays vary in background colour, lighting gain/tint/gradient, kernel
pose, size and per-kernel colour jitter, so a grader cannot memorise a
single template. A separate *lighting-shift* regime (dim, warm) is
provided for robustness testing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GRADES = ["whole_white", "scorched", "shrivelled", "split_broken", "insect_damaged"]
GRADE_INDEX = {g: i for i, g in enumerate(GRADES)}

# Base RGB (0-255) per grade before jitter / lighting.
_BASE_RGB = {
    "whole_white": (233.0, 215.0, 176.0),
    "scorched": (172.0, 112.0, 60.0),
    "shrivelled": (206.0, 176.0, 126.0),
    "split_broken": (226.0, 201.0, 156.0),
    "insect_damaged": (216.0, 191.0, 142.0),
}
_BACKGROUNDS = [
    (56.0, 63.0, 72.0),   # slate
    (74.0, 59.0, 48.0),   # dark wood brown
    (46.0, 70.0, 65.0),   # dark teal
    (82.0, 82.0, 88.0),   # steel grey
    (64.0, 52.0, 70.0),   # muted plum-grey
]


@dataclass
class KernelTruth:
    grade: str
    centre: tuple[float, float]  # (row, col)
    area: int
    angle_deg: float
    scale: float


@dataclass
class Tray:
    image: np.ndarray            # H x W x 3 uint8
    instance_mask: np.ndarray    # H x W int32, 0 = background, k = kernel k
    kernels: list[KernelTruth] = field(default_factory=list)
    lighting: str = "normal"
    seed: int = 0

    @property
    def grade_counts(self) -> dict[str, int]:
        counts = {g: 0 for g in GRADES}
        for k in self.kernels:
            counts[k.grade] += 1
        return counts


def _kernel_patch(rng: np.random.Generator, grade: str, radius: float):
    """Render one kernel in a square patch.

    Returns (rgb float patch HxWx3, boolean mask). Pixels outside the
    mask are zero and must not be composited.
    """
    size = int(np.ceil(radius * 2.6)) | 1  # odd
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    c = size / 2.0
    # Local frame: u along kernel length, v across width (pre-rotation).
    u = (xx - c) / radius
    v = (yy - c) / radius

    scale = 1.0
    if grade == "shrivelled":
        scale = rng.uniform(0.74, 0.92)
    u_s, v_s = u / scale, v / scale

    # Crescent: main ellipse minus offset bite ellipse.
    main = (u_s / 1.0) ** 2 + (v_s / 0.68) ** 2
    bite = ((u_s - 0.05) / 0.92) ** 2 + ((v_s - 0.78) / 0.62) ** 2
    if grade == "shrivelled":
        wobble = 1.0 + 0.10 * np.sin(6.0 * np.arctan2(v_s, u_s) + rng.uniform(0, 6.28))
        mask = (main <= wobble) & (bite > 1.0)
    else:
        mask = (main <= 1.0) & (bite > 1.0)

    cut_face = np.zeros_like(mask)
    if grade == "split_broken":
        jag = 0.06 * np.sin(9.0 * v_s + rng.uniform(0, 6.28))
        keep = u_s < (rng.uniform(-0.15, 0.30) + jag)
        cut_face = mask & keep & (u_s > -0.22)
        mask = mask & keep

    # Colour: base + per-kernel jitter + cross-width shading.
    base = np.array(_BASE_RGB[grade], dtype=np.float64)
    base = base * rng.uniform(0.87, 1.11) * rng.uniform(0.965, 1.035, size=3)
    # Overlap between classes is intentional: some scorched kernels are
    # only lightly browned, some whole kernels are dull.
    if grade == "scorched" and rng.random() < 0.35:
        base = base * 0.55 + np.array(_BASE_RGB["whole_white"]) * 0.45
    if grade == "whole_white" and rng.random() < 0.30:
        base = base * rng.uniform(0.82, 0.92)
    shade = 1.0 - 0.16 * np.clip(v_s, -1, 1) ** 2 - 0.05 * np.clip(u_s, -1, 1)
    patch = np.zeros((size, size, 3), dtype=np.float64)
    for ch in range(3):
        patch[..., ch] = base[ch] * shade

    # Fine grain.
    patch += rng.normal(0, 4.5, patch.shape)

    if grade == "scorched":
        # Darker roast patches (random gaussian blobs).
        for _ in range(rng.integers(2, 6)):
            pu, pv = rng.uniform(-0.8, 0.8), rng.uniform(-0.5, 0.3)
            sigma = rng.uniform(0.18, 0.42)
            blob = np.exp(-(((u_s - pu) ** 2 + (v_s - pv) ** 2) / (2 * sigma ** 2)))
            dark = np.array([104.0, 58.0, 30.0]) * rng.uniform(0.85, 1.15)
            w = np.clip(blob * rng.uniform(0.55, 0.95), 0, 1)[..., None]
            patch = patch * (1 - w) + dark * w
    elif grade == "shrivelled":
        # Wrinkle stripes across the width.
        phase = rng.uniform(0, 6.28)
        wrinkle = 0.5 + 0.5 * np.sin(16.0 * u_s + 2.5 * np.sin(5.0 * v_s) + phase)
        patch *= (1.0 - 0.22 * wrinkle)[..., None]
    elif grade == "split_broken":
        # Pale flat interior near the cut.
        interior = np.array([243.0, 228.0, 194.0]) * rng.uniform(0.92, 1.02)
        w = (cut_face.astype(np.float64) * 0.85)[..., None]
        patch = patch * (1 - w) + interior * w
    elif grade == "insect_damaged":
        # Dark bore holes, sometimes with a short tunnel.
        hole_rgb = np.array([58.0, 40.0, 26.0])
        for _ in range(rng.integers(1, 4) if rng.random() < 0.25 else rng.integers(3, 8)):
            pu, pv = rng.uniform(-0.75, 0.75), rng.uniform(-0.45, 0.15)
            hr = rng.uniform(0.07, 0.16)
            hole = ((u_s - pu) ** 2 + (v_s - pv) ** 2) <= hr ** 2
            if rng.random() < 0.4:  # tunnel: elongated hole
                hole |= (((u_s - pu - 0.18) / 0.30) ** 2 + ((v_s - pv) / 0.07) ** 2) <= 1.0
            patch[hole & mask] = hole_rgb * rng.uniform(0.8, 1.25)

    return patch, mask


def _rotate_patch(patch: np.ndarray, mask: np.ndarray, angle_deg: float):
    """Nearest-neighbour rotation of a square patch about its centre."""
    size = mask.shape[0]
    c = size / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    src_x = c + cos_t * (xx - c) + sin_t * (yy - c)
    src_y = c - sin_t * (xx - c) + cos_t * (yy - c)
    ix = np.round(src_x).astype(int)
    iy = np.round(src_y).astype(int)
    valid = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
    ix_c, iy_c = np.clip(ix, 0, size - 1), np.clip(iy, 0, size - 1)
    rot_mask = mask[iy_c, ix_c] & valid
    rot_patch = patch[iy_c, ix_c] * rot_mask[..., None]
    return rot_patch, rot_mask


def render_tray(seed: int, size: int = 256, grid: int = 4,
                lighting: str = "normal",
                grade_weights: np.ndarray | None = None) -> Tray:
    """Render one tray with ``grid*grid`` kernels on a jittered grid."""
    rng = np.random.default_rng(seed)
    bg = np.array(_BACKGROUNDS[rng.integers(len(_BACKGROUNDS))], dtype=np.float64)
    bg = bg * rng.uniform(0.9, 1.1, size=3)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    # Background with a soft directional gradient + grain.
    gx, gy = rng.uniform(-1, 1, size=2)
    grad = 1.0 + 0.10 * (gx * (xx / size - 0.5) + gy * (yy / size - 0.5))
    image = np.zeros((size, size, 3), dtype=np.float64)
    for ch in range(3):
        image[..., ch] = bg[ch] * grad
    image += rng.normal(0, 3.0, image.shape)

    instance = np.zeros((size, size), dtype=np.int32)
    kernels: list[KernelTruth] = []
    weights = grade_weights
    if weights is None:
        weights = np.array([0.34, 0.16, 0.16, 0.17, 0.17])
    weights = weights / weights.sum()
    cell = size / grid
    kid = 0
    for r in range(grid):
        for col in range(grid):
            grade = GRADES[int(rng.choice(len(GRADES), p=weights))]
            radius = rng.uniform(19.0, 25.0)
            patch, mask = _kernel_patch(rng, grade, radius)
            angle = float(rng.uniform(0, 360))
            patch, mask = _rotate_patch(patch, mask, angle)
            ps = mask.shape[0]
            placed = False
            for _attempt in range(8):
                cy = (r + 0.5) * cell + rng.uniform(-7, 7)
                cx = (col + 0.5) * cell + rng.uniform(-7, 7)
                top, left = int(round(cy - ps / 2)), int(round(cx - ps / 2))
                y0, y1 = max(top, 0), min(top + ps, size)
                x0, x1 = max(left, 0), min(left + ps, size)
                if y1 <= y0 or x1 <= x0:
                    continue
                sub_mask = mask[y0 - top:y1 - top, x0 - left:x1 - left]
                if np.any(instance[y0:y1, x0:x1][sub_mask] > 0):
                    continue  # would overlap an earlier kernel; retry pose
                # Soft drop shadow, offset down-right, before the kernel.
                sh_y0, sh_y1 = min(y0 + 3, size), min(y1 + 3, size)
                sh_x0, sh_x1 = min(x0 + 3, size), min(x1 + 3, size)
                shadow = sub_mask[:sh_y1 - sh_y0, :sh_x1 - sh_x0]
                region = image[sh_y0:sh_y1, sh_x0:sh_x1]
                region[shadow] *= 0.72
                image[sh_y0:sh_y1, sh_x0:sh_x1] = region
                sub_patch = patch[y0 - top:y1 - top, x0 - left:x1 - left]
                image[y0:y1, x0:x1][sub_mask] = sub_patch[sub_mask]
                kid += 1
                instance[y0:y1, x0:x1][sub_mask] = kid
                kernels.append(KernelTruth(
                    grade=grade, centre=(float(cy), float(cx)),
                    area=int(sub_mask.sum()), angle_deg=angle, scale=radius))
                placed = True
                break
            if not placed:
                continue

    # Global lighting.
    if lighting == "normal":
        gain = rng.uniform(0.88, 1.12)
        tint = rng.uniform(0.94, 1.06, size=3)
    elif lighting == "shift":
        # Dim, warm inspection-lamp failure mode.
        gain = rng.uniform(0.58, 0.72)
        tint = np.array([1.18, 0.97, 0.74]) * rng.uniform(0.95, 1.05, size=3)
    elif lighting == "bright_cool":
        gain = rng.uniform(1.18, 1.32)
        tint = np.array([0.90, 0.98, 1.14]) * rng.uniform(0.95, 1.05, size=3)
    else:
        raise ValueError(f"unknown lighting regime: {lighting!r}")
    image = image * gain * tint[None, None, :]
    image += rng.normal(0, 2.0, image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    return Tray(image=image, instance_mask=instance, kernels=kernels,
                lighting=lighting, seed=seed)


def render_dataset(n_trays: int, seed_start: int, lighting: str = "normal",
                   size: int = 256) -> list[Tray]:
    """Render ``n_trays`` trays with consecutive seeds (tray-disjoint splits
    are obtained by using disjoint seed ranges)."""
    return [render_tray(seed_start + i, size=size, lighting=lighting)
            for i in range(n_trays)]
