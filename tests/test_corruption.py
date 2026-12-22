import numpy as np
import pytest

from proxfill.corruption import (build_shape_bank, apply_sensor_missing, apply_iid_missing,
                                 validate_generator, hole_statistics)


def maps():
    a, b = np.ones((2, 48, 64), np.float32)
    a[4:7, 5:10] = 0
    b[22:27, 25:30] = 0
    a[1, 1] = 0  # below the shape area threshold
    return a, b


def test_statistics_and_bank():
    a, b = maps()
    shapes, prob = build_shape_bank([a, b])
    assert [int(m.sum()) for m, _ in shapes] == [15, 25]
    assert prob.shape == (30, 40)
    assert prob.sum() == pytest.approx(1)
    assert hole_statistics(a)["components"] == 2
    assert hole_statistics(a)["mean_area"] == 8


def test_exclusion_repeatability_and_native_preservation():
    a, b = maps()
    bank = build_shape_bank([a, b])
    full = np.ones_like(a)
    def draw():
        return apply_sensor_missing(full, bank, .001, np.random.default_rng(4), exclude_source=0)
    first = draw()
    assert (first == 0).sum() == 25
    np.testing.assert_equal(first, draw())
    np.testing.assert_equal(full, 1)
    for sev in (0, .05, .2):
        x = apply_sensor_missing(a, bank, sev, np.random.default_rng(3))
        assert np.all(x[a == 0] == 0)
        if sev == 0:
            np.testing.assert_equal(a, x)


def test_budget_extension_preserves_previous_mask():
    a, b = maps()
    bank = build_shape_bank([a, b])
    masks = [apply_sensor_missing(a, bank, .2, np.random.default_rng(7), tries_per_shape=k) <= 0
             for k in (12, 120)]
    assert np.all(masks[1][masks[0]])


def test_generator_interfaces():
    a, b = maps()
    bank = build_shape_bank([a, b])
    assert set(validate_generator([a, b], bank, .1)) == {"native", "sensor_calibrated", "iid"}
    np.testing.assert_equal(apply_iid_missing(a, 1, np.random.default_rng(1)), 0)
    with pytest.raises(ValueError):
        apply_sensor_missing(a, bank, 1.2, np.random.default_rng(9))


def test_empty_bank_is_identity():
    depth = np.ones((12, 20), np.float32)
    bank = build_shape_bank([depth])
    np.testing.assert_equal(apply_sensor_missing(depth, bank, .5, np.random.default_rng(0)), depth)
