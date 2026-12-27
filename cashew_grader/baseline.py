"""Colour-threshold rule baseline.

A hand-written decision list of the kind a packing shed might code up
first: dark holes -> insect, small pale half -> split, brown -> scorched,
small + wrinkly -> shrivelled, otherwise whole white. Thresholds are
fixed a priori from the grade definitions, not fitted to the test set.
"""
from __future__ import annotations

import numpy as np

from .features import feature_dict
from .renderer import GRADE_INDEX


def predict_one(values: np.ndarray) -> int:
    f = feature_dict(values)
    # Insect: enclosed dark bore holes.
    if f["hole_fraction"] > 0.018 and f["very_dark_fraction"] > 0.008:
        return GRADE_INDEX["insect_damaged"]
    if f["very_dark_fraction"] > 0.045:
        return GRADE_INDEX["insect_damaged"]
    # Scorched: brown = low luma, high red/blue ratio.
    if f["rel_luma"] < 2.05 and f["red_blue_ratio"] > 1.55:
        return GRADE_INDEX["scorched"]
    if f["red_blue_ratio"] > 1.95 and f["rel_luma"] < 2.35:
        return GRADE_INDEX["scorched"]
    # Split/broken: much smaller than a whole kernel, pale cut face.
    if f["area"] < 520 and f["rel_luma"] > 2.55:
        return GRADE_INDEX["split_broken"]
    # Shrivelled: small, rough edge, strong wrinkle texture.
    if f["area"] < 640 and (f["texture_grad_rel"] > 0.11 or f["compactness"] > 2.6):
        return GRADE_INDEX["shrivelled"]
    if f["area"] < 470:
        return GRADE_INDEX["split_broken"]
    return GRADE_INDEX["whole_white"]


def predict(x: np.ndarray) -> np.ndarray:
    return np.array([predict_one(row) for row in np.atleast_2d(x)], dtype=int)
