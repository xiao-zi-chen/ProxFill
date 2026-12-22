"""Test the effect of moving invalid points in 3D."""
from __future__ import annotations
import locations as loc

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


from proxfill.corruption import apply_sensor_missing, build_shape_bank   # noqa: E402

METRIC_KEYS = ["Objects Precision", "Objects Recall", "Objects F-measure",
               "Boundary Precision", "Boundary Recall", "Boundary F-measure",
               "obj_detected_075_percentage"]


def intrinsics(xyz):
    """Recover (fx, fy, cx, cy) from the valid points. Exact for OSD/OCID."""
    valid = xyz[2] > 0
    h, w = xyz[2].shape
    vv, uu = np.mgrid[0:h, 0:w]
    X, Y, Z = xyz[0][valid], xyz[1][valid], xyz[2][valid]
    A = np.stack([X / Z, np.ones_like(X)], 1)
    fx, cx = np.linalg.lstsq(A, uu[valid].astype(np.float64), rcond=None)[0]
    B = np.stack([Y / Z, np.ones_like(Y)], 1)
    fy, cy = np.linalg.lstsq(B, vv[valid].astype(np.float64), rcond=None)[0]
    return fx, fy, cx, cy


def place_on_ray(xyz, target_z):
    """Put every invalid pixel on its own camera ray at depth `target_z` (scalar or map)."""
    out = xyz.copy()
    invalid = xyz[2] <= 0
    if not invalid.any() or invalid.all():
        return out
    fx, fy, cx, cy = intrinsics(xyz)
    h, w = xyz[2].shape
    vv, uu = np.mgrid[0:h, 0:w]
    z = np.broadcast_to(target_z, (h, w)) if np.ndim(target_z) == 0 else target_z
    out[0][invalid] = (uu[invalid] - cx) * z[invalid] / fx
    out[1][invalid] = (vv[invalid] - cy) * z[invalid] / fy
    out[2][invalid] = z[invalid]
    return out


def proxfill(xyz, tau=8.0):
    invalid = xyz[2] <= 0
    if not invalid.any() or invalid.all() or tau <= 0:
        return xyz.copy()
    dist, idx = cv2.distanceTransformWithLabels(invalid.astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    target = invalid & (dist <= tau)
    if not target.any():
        return xyz.copy()
    ys, xs = np.nonzero(~invalid)
    lut = np.zeros(int(idx.max()) + 1, dtype=np.int64)
    lut[idx[~invalid]] = np.arange(ys.size)
    src = lut[idx[target]]
    out = xyz.copy()
    for ch in range(3):
        out[ch][target] = xyz[ch][ys[src], xs[src]]
    return out


def variants(xyz, rng):
    """All policies share the same invalid pixel set; only their 3D placement differs.

    Every placement here stays inside the frame's own valid depth range. An earlier version
    also tried planes outside that range (at 0.9x the nearest and 1.5x the farthest valid
    depth); those are reported separately and are NOT a clean test of the mechanism, because
    putting a third of the frame at an extreme depth shifts the global statistics of the
    point cloud and therefore changes how the *valid* points are encoded too. The variants
    below are matched on range, so the only thing that differs is spatial structure.
    """
    valid = xyz[2] > 0
    if not valid.any():
        return {"zeros": xyz.copy()}
    z = xyz[2][valid]
    zmed = float(np.median(z))
    h, w = xyz[2].shape
    # shuffle the depths ProxFill would have written: identical value distribution, but each
    # value sent to the wrong pixel. Isolates "locally correct" from "plausible in aggregate".
    filled = proxfill(xyz, 8.0)
    invalid = xyz[2] <= 0
    shuffled = xyz[2].copy()
    vals = filled[2][invalid]
    shuffled[invalid] = rng.permutation(vals)
    return {
        "zeros":       xyz.copy(),                       # published: a surface at the lens
        "plane_median": place_on_ray(xyz, zmed),         # coherent surface, wrong place
        "shuffled":    place_on_ray(xyz, shuffled),      # right depths, wrong pixels
        "proxfill":    proxfill(xyz, 8.0),               # the locally correct surface
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["osd", "ocid"], default="osd")
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--count", type=int, default=111)
    ap.add_argument("--severities", type=float, nargs="+", default=[0.0, 0.2])
    ap.add_argument("--seed-base", type=int, default=20260831)
    ap.add_argument("--no-filter", action="store_true",
                    help="disable the depth-validity post-filter; it keys on z<=0 and is "
                         "therefore inert for every relocated variant, which would confound "
                         "any comparison against the published zeros encoding")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    sys.path[:0] = [str(loc.UCN/"lib"), str(loc.UCN)]
    from fcn.config import cfg
    from locations import cfg_from_file
    from datasets.ocid_object import OCIDObject
    from datasets.osd_object import OSDObject
    from fcn.test_dataset import clustering_features, filter_labels_depth
    from utils.evaluation import multilabel_metrics
    import networks

    cfg_from_file(str(loc.CONFIG))
    cfg.MODE = "TEST"
    cfg.gpu_id = 0
    cfg.device = torch.device("cuda:0")
    is_osd = args.dataset == "osd"
    ds = (OSDObject("test", osd_object_path=args.dataset_root) if is_osd
          else OCIDObject("test", ocid_object_path=args.dataset_root))
    ck = torch.load(str(loc.WEIGHTS),
                    map_location="cpu")
    if isinstance(ck, dict) and "model" in ck:
        ck = ck["model"]
    net = networks.seg_resnet34_8s_embedding(ds.num_classes, cfg.TRAIN.NUM_UNITS, ck).cuda().eval()
    threshold = 0.8 if is_osd else 0.5
    SEED = 20260917

    total = min(args.count, len(ds.image_files if is_osd else ds.image_paths))
    samples = [ds[i] for i in range(total)]
    clouds = [s["depth"].numpy() for s in samples]
    bank = build_shape_bank([c[2] for c in clouds])
    print(f"{args.dataset}: {total} frames, bank {len(bank[0])}", flush=True)

    def run(sample, arr):
        db = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.float32).unsqueeze(0).cuda()
        img = sample["image_color"].unsqueeze(0).cuda()
        lab = sample["label"].unsqueeze(0).cuda()
        torch.manual_seed(SEED)
        with torch.inference_mode():
            out, _ = clustering_features(net(img, lab, db).detach(), num_seeds=100)
            if not args.no_filter:
                out = filter_labels_depth(out, db, threshold)
        m = multilabel_metrics(out.squeeze().cpu().numpy(), lab.squeeze().cpu().numpy())
        m = m[0] if isinstance(m, tuple) else m
        return {k: float(v) for k, v in m.items()}

    rows = []
    for i, (sample, raw) in enumerate(zip(samples, clouds)):
        entry = {"index": i}
        for sev in args.severities:
            if sev <= 0:
                degraded = raw
            else:
                corrupted = apply_sensor_missing(raw[2].copy(), bank, sev,
                                                 np.random.default_rng(args.seed_base + i),
                                                 exclude_source=i)
                degraded = raw.copy()
                degraded[:, (corrupted <= 0) & (raw[2] > 0)] = 0
            for name, arr in variants(degraded, np.random.default_rng(args.seed_base + i)).items():
                entry[f"sev{sev:g}|{name}"] = run(sample, arr)
        rows.append(entry)
        if len(rows) % 25 == 0:
            print(f"  {len(rows)}/{total}", flush=True)

    keys = [k for k in rows[0] if "|" in k]
    summary = {k: {m: float(np.mean([r[k][m] for r in rows])) for m in METRIC_KEYS}
               for k in keys}
    Path(args.output).write_text(json.dumps(
        {"protocol": {"dataset": args.dataset, "frames": len(rows),
                      "severities": args.severities, "seed_base": args.seed_base,
                      "note": "only the 3D placement of invalid pixels differs between "
                              "variants; the invalid pixel SET is identical"},
         "summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    print(f"\n{'variant':<22}" + "".join(f"{'sev'+format(s,'g'):>12}" for s in args.severities))
    order = ["zeros", "plane_median", "shuffled", "proxfill"]
    for name in order:
        cells = "".join(f"{summary[f'sev{s:g}|{name}']['Objects F-measure']*100:>12.2f}"
                        for s in args.severities if f"sev{s:g}|{name}" in summary)
        print(f"{name:<22}{cells}")


if __name__ == "__main__":
    main()
