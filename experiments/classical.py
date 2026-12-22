"""Additional baselines in the matched OSD comparison."""
import cv2
import numpy as np
from scipy.spatial import cKDTree
from proxfill import proxfill

VARIANTS = ('zeros', 'proxfill', 'nearest_all', 'nearest_ray', 'telea_all', 'telea_gate', 'rgb_guided_gate')
METRICS = ('Objects Precision', 'Objects Recall', 'Objects F-measure',
           'Boundary Precision', 'Boundary Recall', 'Boundary F-measure', 'obj_detected_075_percentage')


def nearest(xyz, tau):
    out = proxfill(xyz, tau)
    return out, (out[2] > 0) & (xyz[2] <= 0)


def fit_rays(xyz):
    valid = xyz[2] > 0
    vv, uu = np.indices(valid.shape)
    x, y, z = xyz[:, valid].astype(np.float64)
    fx, cx = np.linalg.lstsq(np.stack([x/z, np.ones_like(z)], 1), uu[valid], rcond=None)[0]
    fy, cy = np.linalg.lstsq(np.stack([y/z, np.ones_like(z)], 1), vv[valid], rcond=None)[0]
    error = max(np.max(np.abs(fx*x/z+cx-uu[valid])), np.max(np.abs(fy*y/z+cy-vv[valid])))
    assert error < 0.1
    rays = np.stack([(uu-cx)/fx, (vv-cy)/fy, np.ones_like(uu)]).astype('float32')
    return rays, float(error)


def make_variants(bgr, xyz, names=VARIANTS):
    invalid = xyz[2] <= 0
    prox, target = nearest(xyz, 8)
    all_fill, _ = nearest(xyz, np.inf)
    output = {'zeros': xyz.copy(), 'proxfill': prox, 'nearest_all': all_fill}
    if any(name not in output for name in names):
        rays, residual = fit_rays(xyz)
        ray = xyz.copy()
        ray[:, target] = rays[:, target]*prox[2, target]
        output['nearest_ray'] = ray
        depth_mm = np.ascontiguousarray(xyz[2]*1000, dtype=np.float32)
        telea = cv2.inpaint(depth_mm, invalid.astype('uint8'), 3, cv2.INPAINT_TELEA)/1000
        assert np.isfinite(telea).all() and np.all(telea[invalid] > 0)
        for name, mask in [('telea_all', invalid), ('telea_gate', target)]:
            filled = xyz.copy()
            filled[:, mask] = rays[:, mask]*telea[mask]
            output[name] = filled
        yv, xv = np.nonzero(~invalid)
        yt, xt = np.nonzero(target)
        rgb = bgr.astype(np.float32)/255
        # Fixed, untuned classical joint spatial/color weighted depth estimator.
        distances, ids = cKDTree(np.stack([yv, xv], 1)).query(np.stack([yt, xt], 1), k=32, workers=4)
        color_diff = rgb[yv[ids], xv[ids]]-rgb[yt, xt][:, None, :]
        weights = np.exp(-distances**2/(2*4**2)-np.sum(color_diff**2, 2)/(2*(25/255)**2))
        weights[distances > 8] = 0
        denominator = weights.sum(1)
        z = prox[2, target].copy()
        reliable = denominator > 1e-30
        z[reliable] = ((weights*xyz[2, yv[ids], xv[ids]]).sum(1)[reliable]/denominator[reliable])
        filled = xyz.copy()
        filled[:, target] = rays[:, target]*z
        output['rgb_guided_gate'] = filled
    else:
        residual = None
    for name in names:
        arr = output[name]
        assert np.array_equal(arr[:, ~invalid], xyz[:, ~invalid]), name
        assert np.isfinite(arr).all(), name
        if name in ('proxfill', 'nearest_ray', 'telea_gate', 'rgb_guided_gate'):
            assert np.array_equal((arr[2] > 0) & invalid, target), name
    return {n: output[n] for n in names}, {'invalid': int(invalid.sum()), 'gated_fill': int(target.sum()),
                                          'ray_fit_error_px': residual}
