import numpy as np

from cashew_grader.renderer import render_tray
from cashew_grader.segmentation import (
    background_colour, closing, colour_distance, connected_components,
    dilate, erode, opening, otsu_threshold, segment_kernels,
)


def test_background_colour_from_border():
    img = np.full((20, 20, 3), (50, 60, 70), dtype=np.uint8)
    img[5:15, 5:15] = (230, 220, 200)
    assert np.allclose(background_colour(img), [50, 60, 70])


def test_colour_distance_zero_at_background():
    img = np.full((4, 4, 3), (10, 20, 30), dtype=np.uint8)
    assert np.allclose(colour_distance(img, np.array([10., 20., 30.])), 0)


def test_otsu_separates_bimodal():
    values = np.concatenate([np.random.default_rng(0).normal(10, 2, 500),
                             np.random.default_rng(1).normal(100, 5, 500)])
    thresh = otsu_threshold(values)
    assert 14 < thresh < 90


def test_otsu_constant_input():
    assert np.isfinite(otsu_threshold(np.full(100, 5.0)))


def test_erode_shrinks():
    mask = np.zeros((7, 7), bool); mask[2:5, 2:5] = True
    assert erode(mask).sum() == 1


def test_dilate_grows():
    mask = np.zeros((7, 7), bool); mask[3, 3] = True
    assert dilate(mask).sum() == 9


def test_opening_removes_single_pixel():
    mask = np.zeros((9, 9), bool); mask[4, 4] = True; mask[1:4, 1:4] = True
    out = opening(mask)
    assert not out[4, 4] and out[2, 2]


def test_closing_fills_single_hole():
    mask = np.ones((7, 7), bool); mask[3, 3] = False
    assert closing(mask)[3, 3]


def test_connected_components_counts_blobs():
    mask = np.zeros((10, 10), bool)
    mask[1:3, 1:3] = True; mask[6:9, 6:9] = True; mask[1, 8] = True
    labels, n = connected_components(mask)
    assert n == 3
    assert set(np.unique(labels)) == {0, 1, 2, 3}


def test_connected_components_diagonal_is_connected():
    mask = np.zeros((5, 5), bool); mask[1, 1] = mask[2, 2] = True
    _labels, n = connected_components(mask)
    assert n == 1


def test_connected_components_empty():
    labels, n = connected_components(np.zeros((6, 6), bool))
    assert n == 0 and labels.max() == 0


def test_segment_finds_most_kernels():
    tray = render_tray(30_000)
    comps = segment_kernels(tray.image)
    assert 13 <= len(comps) <= 19
    assert all(c.area >= 120 for c in comps)


def test_segment_centroids_near_truth():
    tray = render_tray(30_001)
    comps = segment_kernels(tray.image)
    hits = 0
    for kernel in tray.kernels:
        if any(np.hypot(c.centroid[0] - kernel.centre[0],
                        c.centroid[1] - kernel.centre[1]) <= 22 for c in comps):
            hits += 1
    assert hits >= 14


def test_segment_blank_tray():
    img = np.full((128, 128, 3), (60, 65, 72), dtype=np.uint8)
    assert segment_kernels(img) == []


def test_segment_under_lighting_shift():
    tray = render_tray(40_000, lighting="shift")
    assert len(segment_kernels(tray.image)) >= 12
