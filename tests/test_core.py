import cv2
import numpy as np
import pytest

from proxfill import proxfill, TAU_DEFAULT


def test_gate_is_inclusive_and_uses_original_donors():
    xyz = np.zeros((3, 1, 12), np.float32)
    xyz[:, 0, 0] = [-.7, .3, 2]
    xyz[:, 0, -1] = [9, 8, 0]
    original = xyz.copy()
    out = proxfill(xyz)
    assert TAU_DEFAULT == 8
    np.testing.assert_equal(xyz, original)
    np.testing.assert_equal(out[:, 0, 8], original[:, 0, 0])
    np.testing.assert_equal(out[:, :, 9:], original[:, :, 9:])
    assert out.dtype == xyz.dtype and not np.shares_memory(out, xyz)
    np.testing.assert_equal(proxfill(xyz, np.inf)[:, 0, -1], original[:, 0, 0])


@pytest.mark.parametrize("value", [-1., 0., 1.5])
def test_uniform_input_returns_independent_copy(value):
    xyz = np.full((3, 3, 2), value)
    copy = proxfill(xyz)
    assert not np.shares_memory(copy, xyz)
    np.testing.assert_equal(copy, xyz)


def test_zero_radius_is_identity_even_for_native_xy():
    xyz = np.array([[[0, 3]], [[1, 4]], [[1, 0]]])
    np.testing.assert_equal(proxfill(xyz, 0), xyz)


@pytest.mark.parametrize("radius", [-.001, np.nan, -np.inf])
def test_bad_radius(radius):
    with pytest.raises(ValueError):
        proxfill(np.ones((3, 2, 2)), radius)


@pytest.mark.parametrize("x", [np.zeros((4, 3, 3)), np.zeros((3, 0, 2)), np.ones((6, 9)),
                               np.full((3, 2, 3), np.nan), np.full((3, 2, 3), np.inf)])
def test_bad_input(x):
    with pytest.raises(ValueError):
        proxfill(x)


def test_reversed_view_and_diagonal():
    xyz = np.zeros((3, 6, 5), np.float64)[:, :, ::-1]
    xyz[:, 0, 0] = [1, -2, .777]
    out = proxfill(xyz, 1)
    np.testing.assert_equal(out[:, 1, 0], xyz[:, 0, 0])
    np.testing.assert_equal(out[:, 1, 1], 0)
    np.testing.assert_equal(proxfill(xyz, 1.5)[:, 1, 1], xyz[:, 0, 0])


def test_labelled_chamfer_and_nonzero_measurements():
    rng = np.random.default_rng(98)
    x = rng.random((3, 22, 39)).astype(np.float32)
    x[2, rng.random((22, 39)) < .86] = 0
    missing = x[2] <= 0
    dist, idx = cv2.distanceTransformWithLabels(missing.astype("uint8"), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
    donors = {idx[y, z]: x[:, y, z] for y, z in zip(*np.nonzero(~missing))}
    expected = x.copy()
    for y, z in zip(*np.nonzero(missing & (dist <= 2))):
        expected[:, y, z] = donors[idx[y, z]]
    np.testing.assert_equal(proxfill(x, 2), expected)
