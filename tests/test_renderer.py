import numpy as np
import pytest

from cashew_grader.renderer import GRADES, render_dataset, render_tray


def test_tray_shapes_and_dtype():
    tray = render_tray(1)
    assert tray.image.shape == (256, 256, 3)
    assert tray.image.dtype == np.uint8
    assert tray.instance_mask.shape == (256, 256)


def test_sixteen_kernels_per_tray():
    tray = render_tray(2)
    assert len(tray.kernels) == 16
    assert sum(tray.grade_counts.values()) == 16


def test_grades_are_valid():
    tray = render_tray(3)
    assert all(k.grade in GRADES for k in tray.kernels)
    assert set(tray.grade_counts) == set(GRADES)


def test_instance_mask_matches_kernel_areas():
    tray = render_tray(4)
    for i, kernel in enumerate(tray.kernels, start=1):
        assert int((tray.instance_mask == i).sum()) == kernel.area
        assert kernel.area > 150


def test_kernels_do_not_overlap():
    tray = render_tray(5)
    total = sum(k.area for k in tray.kernels)
    assert int((tray.instance_mask > 0).sum()) == total


def test_deterministic_per_seed():
    a, b = render_tray(42), render_tray(42)
    assert np.array_equal(a.image, b.image)
    assert [k.grade for k in a.kernels] == [k.grade for k in b.kernels]


def test_different_seeds_differ():
    assert not np.array_equal(render_tray(1).image, render_tray(2).image)


def test_lighting_shift_is_dimmer():
    normal = render_tray(7, lighting="normal")
    shift = render_tray(7, lighting="shift")
    # Same layout/grades, dimmer image.
    assert [k.grade for k in normal.kernels] == [k.grade for k in shift.kernels]
    assert shift.image.mean() < normal.image.mean()


def test_bright_cool_is_brighter_than_shift():
    assert (render_tray(8, lighting="bright_cool").image.mean()
            > render_tray(8, lighting="shift").image.mean())


def test_unknown_lighting_raises():
    with pytest.raises(ValueError):
        render_tray(1, lighting="moonlight")


def test_dataset_seed_range():
    trays = render_dataset(3, 100)
    assert [t.seed for t in trays] == [100, 101, 102]


def test_grade_mix_over_many_trays():
    trays = render_dataset(12, 500)
    counts = {g: 0 for g in GRADES}
    for tray in trays:
        for g, n in tray.grade_counts.items():
            counts[g] += n
    assert all(n > 5 for n in counts.values())
    assert counts["whole_white"] == max(counts.values())


def test_custom_size():
    tray = render_tray(9, size=192, grid=3)
    assert tray.image.shape == (192, 192, 3)
    assert len(tray.kernels) == 9
