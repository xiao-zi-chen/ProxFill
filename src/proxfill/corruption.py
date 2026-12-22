"""Sensor-calibrated corruption using native invalid-region shapes.

The archived OSD validation measures about 14,582 i.i.d. components of mean area
7 pixels, versus 49 native components of mean area 2,017 pixels. Results are
frame averages; see evidence/original/results/corruption_validation_osd.json.

Shapes exclude the current source when other eligible sources exist. The
archived routine falls back to the full bank if that exclusion leaves none;
use multiple source frames to respect the evaluated leave-source-out protocol.
Whole-patch pasting can overshoot the requested added fraction.
"""
from __future__ import annotations

import cv2
import numpy as np

PLACEMENT_GRID = (30, 40)      # coarse empirical map of where this sensor loses depth
MIN_SHAPE_AREA = 4             # 1-3 px specks are kept native, not resampled as "holes"
MAX_PLACEMENT_TRIES = 12


def invalid_mask(depth):
    if depth.ndim != 2 and (depth.ndim != 3 or depth.shape[-1] != 3):
        raise ValueError("Use a 2D depth map, e.g. xyz[2], or an HxWx3 array")
    d = depth if depth.ndim == 2 else depth[..., 2]
    if not np.isfinite(d).all():
        raise ValueError("Normalize invalid depth to zero before corruption")
    return np.asarray(d) <= 0


def build_shape_bank(depth_maps, min_area=MIN_SHAPE_AREA):
    """Harvest native invalid components as reusable binary patches, plus a placement prior.

    Returns (shapes, placement) where `shapes` is a list of (patch, source_index) and
    `placement` is a normalised PLACEMENT_GRID probability map over invalid-pixel locations.
    """
    shapes = []
    placement = np.zeros(PLACEMENT_GRID, dtype=np.float64)
    for source, depth in enumerate(depth_maps):
        invalid = invalid_mask(depth)
        if not invalid.any():
            continue
        placement += cv2.resize(invalid.astype(np.float32),
                                (PLACEMENT_GRID[1], PLACEMENT_GRID[0]),
                                interpolation=cv2.INTER_AREA)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(invalid.astype(np.uint8), 8)
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if area < min_area or w * h > invalid.size // 4:
                continue                      # skip specks and frame-spanning background
            shapes.append(((labels[y:y + h, x:x + w] == i), source))
    if placement.sum() <= 0:
        placement = np.ones(PLACEMENT_GRID)
    return shapes, placement / placement.sum()


def _sample_centre(placement, shape_hw, rng):
    flat = rng.choice(placement.size, p=placement.ravel())
    gy, gx = divmod(int(flat), placement.shape[1])
    cy = (gy + rng.random()) / placement.shape[0]
    cx = (gx + rng.random()) / placement.shape[1]
    return int(cy * shape_hw[0]), int(cx * shape_hw[1])


def apply_sensor_missing(depth, bank, severity, rng, exclude_source=None, *, tries_per_shape=MAX_PLACEMENT_TRIES):
    """Invalidate an extra `severity` fraction of the currently-valid pixels, sensor-style.

    severity is expressed against the VALID pixels, so it is comparable across datasets whose
    native missing fractions differ (OSD 24.3%, OCID 11.5%).
    """
    if not 0 <= severity <= 1 or tries_per_shape < 1:
        raise ValueError("severity must be in [0, 1] and tries_per_shape must be positive")
    shapes, placement = bank
    out = np.array(depth, dtype=np.float32, copy=True)
    invalid = invalid_mask(out)
    target = int(severity * (~invalid).sum())
    if target <= 0 or not shapes:
        return out
    usable = [s for s in shapes if exclude_source is None or s[1] != exclude_source]
    if not usable:
        usable = shapes

    added = np.zeros(invalid.shape, dtype=bool)
    # Count newly-covered valid pixels incrementally over the pasted patch only. Recomputing
    # `added[~invalid].sum()` each try costs a full-frame reduction and dominated the runtime
    # (4.2 s per training step); this is exact, and the RNG draw order is unchanged so every
    # previously generated corruption is reproduced bit for bit.
    covered, tries = 0, 0
    while covered < target and tries < tries_per_shape * len(usable):
        patch, _ = usable[rng.integers(0, len(usable))]
        ph, pw = patch.shape
        if ph >= invalid.shape[0] or pw >= invalid.shape[1]:
            tries += 1
            continue
        if rng.random() < 0.5:
            patch = patch[:, ::-1]
        cy, cx = _sample_centre(placement, invalid.shape, rng)
        y0 = int(np.clip(cy - ph // 2, 0, invalid.shape[0] - ph))
        x0 = int(np.clip(cx - pw // 2, 0, invalid.shape[1] - pw))
        window = added[y0:y0 + ph, x0:x0 + pw]
        covered += int(np.count_nonzero(patch & ~window
                                        & ~invalid[y0:y0 + ph, x0:x0 + pw]))
        window |= patch
        tries += 1

    out[added] = 0
    return out


def apply_iid_missing(depth, severity, rng):
    """The protocol's current model, kept so the two can be compared under one interface."""
    out = np.array(depth, dtype=np.float32, copy=True)
    valid = ~invalid_mask(out)
    drop = valid & (rng.random(valid.shape) < severity)
    out[drop] = 0
    return out


def hole_statistics(depth):
    """Component count / mean area / border affinity of the invalid mask, as in the audit."""
    invalid = invalid_mask(depth)
    if not invalid.any():
        return {"missing_fraction": 0.0, "components": 0, "mean_area": 0.0,
                "border_affinity": None}
    count, _, stats, _ = cv2.connectedComponentsWithStats(invalid.astype(np.uint8), 8)
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    band = np.zeros(invalid.shape, bool)
    band[:12, :] = band[-12:, :] = band[:, :12] = band[:, -12:] = True
    return {"missing_fraction": float(invalid.mean()),
            "components": int(count - 1),
            "mean_area": float(areas.mean()) if areas.size else 0.0,
            "border_affinity": float(invalid[band].mean() / invalid.mean())}


def validate_generator(depth_maps, bank, severity, seed=20260916):
    """Compare native / sensor-calibrated / i.i.d. hole statistics on the same frames."""
    rows = {"native": [], "sensor_calibrated": [], "iid": []}
    for index, depth in enumerate(depth_maps):
        rng = np.random.default_rng(seed + index)
        rows["native"].append(hole_statistics(depth))
        rows["sensor_calibrated"].append(hole_statistics(
            apply_sensor_missing(depth, bank, severity,
                                 np.random.default_rng(seed + index), exclude_source=index)))
        rows["iid"].append(hole_statistics(apply_iid_missing(depth, severity, rng)))

    def agg(records, key):
        values = [r[key] for r in records if r[key] is not None]
        return float(np.mean(values)) if values else float("nan")

    return {name: {key: agg(records, key) for key in
                   ("missing_fraction", "components", "mean_area", "border_affinity")}
            for name, records in rows.items()}
