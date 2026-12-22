"""Local XYZ copying for finite, organized RGB-D point clouds."""
from __future__ import annotations

import cv2
import numpy as np

TAU_DEFAULT = 8.0      # selected on OCID ARID10; OSD and the other OCID splits are held out


def proxfill(xyz: np.ndarray, tau: float = TAU_DEFAULT) -> np.ndarray:
    """Proximity-gated fill of an organized point cloud.

    Args:
        xyz:  (3, H, W) organized point cloud. Invalid points are expected to carry
              z <= 0, which is how the standard loaders encode them after
              `pcloud[np.isnan(pcloud)] = 0`.
        tau:  fill radius in pixels. 0 disables filling, inf fills unconditionally.

    Returns:
        A copy of `xyz` with invalid points within `tau` px of a valid one replaced by
        their nearest valid neighbour. Measured points are never modified, so any
        downstream difference is attributable to hole handling alone.
    """
    if not isinstance(xyz, np.ndarray) or xyz.ndim != 3 or xyz.shape[0] != 3 or 0 in xyz.shape:
        raise ValueError("xyz must be a nonempty (3, height, width) NumPy array")
    if xyz.dtype.kind not in "fiu" or not np.isfinite(xyz).all():
        raise ValueError("Expected finite real coordinates. Apply the dataset loader first.")
    tau = float(tau)
    if np.isnan(tau) or tau < 0:
        raise ValueError("tau must be nonnegative (positive infinity is allowed)")
    invalid = xyz[2] <= 0
    if not invalid.any() or invalid.all() or tau <= 0:
        return xyz.copy()

    # distanceTransformWithLabels gives, for every invalid pixel, both the distance to the
    # nearest valid pixel and a label identifying which one it is -- the gate and the fill
    # source come from a single pass.
    dist, idx = cv2.distanceTransformWithLabels(
        invalid.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)

    target = invalid & (dist <= tau)
    if not target.any():
        return xyz.copy()

    ys, xs = np.nonzero(~invalid)
    lut = np.zeros(int(idx.max()) + 1, dtype=np.int64)
    lut[idx[~invalid]] = np.arange(ys.size)
    src = lut[idx[target]]

    out = xyz.copy()
    for channel in range(3):
        out[channel][target] = xyz[channel][ys[src], xs[src]]
    return out
