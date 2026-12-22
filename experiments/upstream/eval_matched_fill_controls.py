"""Fixed-mask locality and camera-ray controls for ProxFill (no post-filter)."""
from __future__ import annotations
import locations as loc

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

VARIANTS = ("zeros", "proxfill", "nearest_ray", "shuffle_xyz", "shuffle_ray")
METRICS = ("Objects Precision", "Objects Recall", "Objects F-measure",
           "Boundary Precision", "Boundary Recall", "Boundary F-measure",
           "obj_detected_075_percentage")


def make_variants(xyz, seed, tau=8.0, ray_controls=True):
    invalid = xyz[2] <= 0
    filled = xyz.copy()
    target = np.zeros_like(invalid)
    if invalid.any() and not invalid.all():
        dist, labels = cv2.distanceTransformWithLabels(
            invalid.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        target = invalid & (dist <= tau)
        ys, xs = np.nonzero(~invalid)
        lut = np.zeros(int(labels.max()) + 1, dtype=np.int64)
        lut[labels[~invalid]] = np.arange(len(ys))
        src = lut[labels[target]]
        filled[:, target] = xyz[:, ys[src], xs[src]]

    names = VARIANTS if ray_controls else ("zeros", "proxfill", "shuffle_xyz")
    out = {name: filled.copy() for name in names}
    out["zeros"] = xyz.copy()
    stats = {"invalid_pixels": int(invalid.sum()), "filled_pixels": int(target.sum()),
             "remaining_zero_pixels": int((invalid & ~target).sum())}
    if target.any():
        permutation = np.random.default_rng(seed).permutation(int(target.sum()))
        out["shuffle_xyz"][:, target] = filled[:, target][:, permutation]
    if target.any() and ray_controls:
        # Fit the original camera rays using only existing positive-depth points.
        vv, uu = np.indices(invalid.shape)
        valid = ~invalid
        X, Y, Z = xyz[:, valid].astype(np.float64)
        fx, cx = np.linalg.lstsq(np.stack([X / Z, np.ones_like(Z)], 1), uu[valid], rcond=None)[0]
        fy, cy = np.linalg.lstsq(np.stack([Y / Z, np.ones_like(Z)], 1), vv[valid], rcond=None)[0]
        residual = max(np.max(np.abs(fx * X / Z + cx - uu[valid])),
                       np.max(np.abs(fy * Y / Z + cy - vv[valid])))
        if not np.isfinite(residual) or residual > 0.1:
            raise ValueError(f"Camera-ray fit residual is {residual} pixels")
        stats["ray_fit_max_error_px"] = float(residual)
        for name, z in [("nearest_ray", filled[2, target]),
                        ("shuffle_ray", filled[2, target][permutation])]:
            out[name][0, target] = (uu[target] - cx) * z / fx
            out[name][1, target] = (vv[target] - cy) * z / fy
            out[name][2, target] = z
    # These checks protect the experimental contrast on every real frame.
    for name, arr in out.items():
        assert np.array_equal(arr[:, ~target], xyz[:, ~target]), name
        assert np.isfinite(arr).all(), name
        if name != "zeros":
            assert np.array_equal(arr[2] > 0, filled[2] > 0), name
            assert np.array_equal(np.sort(arr[2, target]), np.sort(filled[2, target])), name
    if target.any():
        for ch in range(3):
            assert np.array_equal(np.sort(out["shuffle_xyz"][ch, target]),
                                  np.sort(filled[ch, target]))
    return out, stats


def self_test():
    vv, uu = np.indices((48, 64))
    z = (1 + uu / 100 + vv / 200).astype(np.float32)
    xyz = np.stack([(uu - 32) * z / 60, (vv - 24) * z / 61, z]).astype(np.float32)
    xyz[:, 5:43, 4:60] = 0
    variants, stats = make_variants(xyz, 7)
    assert 0 < stats["filled_pixels"] < stats["invalid_pixels"]
    target = (xyz[2] == 0) & (variants["proxfill"][2] > 0)
    assert np.array_equal(variants["proxfill"][2], variants["nearest_ray"][2])
    assert not np.array_equal(variants["proxfill"], variants["nearest_ray"])
    a = variants["proxfill"][:, target].T
    b = variants["shuffle_xyz"][:, target].T
    assert np.array_equal(a[np.lexsort(a.T)], b[np.lexsort(b.T)])
    for special in [np.zeros_like(xyz), np.ones_like(xyz)]:
        unchanged, _ = make_variants(special, 7)
        assert all(np.array_equal(v, special) for v in unchanged.values())
    print("PASS: fixed mask, preserved valid points, XYZ/depth multisets, ray geometry, empty/full validity")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dataset", choices=["osd", "ocid"])
    ap.add_argument("--dataset-root")
    ap.add_argument("--count", type=int, default=111)
    ap.add_argument("--severities", type=float, nargs="+", default=[0.0, 0.2])
    ap.add_argument("--corruption-seed", type=int, default=20260831)
    ap.add_argument("--shuffle-seed", type=int, default=20260926)
    ap.add_argument("--clustering-seed", type=int, default=20260917)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--xyz-only", action="store_true", help="Keep exact XYZ-copy/shuffle controls; omit fitted camera rays on non-pinhole point clouds")
    ap.add_argument("--output")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.dataset and args.dataset_root and args.output):
        ap.error("dataset, dataset-root and output are required")

    import torch
    sys.path[:0] = [str(loc.UCN/"lib"), str(loc.UCN)]
    from proxfill.corruption import apply_sensor_missing, build_shape_bank
    from fcn.config import cfg
    from locations import cfg_from_file
    from datasets.ocid_object import OCIDObject
    from datasets.osd_object import OSDObject
    from fcn.test_dataset import clustering_features
    from utils.evaluation import multilabel_metrics
    import networks

    torch.set_num_threads(4)
    cfg_path = str(loc.CONFIG)
    ckpt = str(loc.WEIGHTS)
    cfg_from_file(cfg_path)
    cfg.MODE = "TEST"
    cfg.gpu_id = 0
    cfg.device = torch.device("cuda:0")
    is_osd = args.dataset == "osd"
    ds = (OSDObject("test", osd_object_path=args.dataset_root) if is_osd else
          OCIDObject("test", ocid_object_path=args.dataset_root))
    paths = ds.image_files if is_osd else ds.image_paths
    pool = [i for i, p in enumerate(paths) if is_osd or "ARID20" in str(p) or "YCB10" in str(p)]
    indices = [pool[i] for i in np.linspace(0, len(pool) - 1, min(args.count, len(pool)), dtype=int)]
    weights = torch.load(ckpt, map_location="cpu")
    if isinstance(weights, dict) and "model" in weights:
        weights = weights["model"]
    net = networks.seg_resnet34_8s_embedding(ds.num_classes, cfg.TRAIN.NUM_UNITS, weights).cuda().eval()
    samples = [ds[i] for i in indices]
    clouds = [s["depth"].numpy() for s in samples]
    bank = build_shape_bank([c[2] for c in clouds])
    variant_names = list(VARIANTS) if not args.xyz_only else ["zeros", "proxfill", "shuffle_xyz"]
    protocol = dict(vars(args), tau=8, post_filter=False, variants=variant_names,
                    indices=indices, checkpoint=ckpt, checkpoint_sha256=sha256(ckpt),
                    config_sha256=sha256(cfg_path), script_sha256=sha256(__file__),
                    corruption_script_sha256=sha256(str(loc.REPO/"src/proxfill/corruption.py")),
                    torch_version=torch.__version__, opencv_version=cv2.__version__,
                    gpu=torch.cuda.get_device_name(),
                    note="Filled variants have identical masks and depth multisets. XYZ shuffle also preserves triplets. No test-set selection. CUDA reductions may be nondeterministic.")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise FileExistsError(out_path)
    rows = []
    started = time.monotonic()

    def save(complete=False):
        summary = {key: {m: float(np.mean([r[key][m] for r in rows])) for m in METRICS}
                   for key in rows[0] if "|" in key} if rows else {}
        doc = {"complete": complete, "protocol": protocol, "summary": summary,
               "rows": rows, "elapsed_seconds": time.monotonic() - started}
        target = out_path if complete else out_path.with_suffix(".partial.json")
        temp = target.with_suffix(target.suffix + ".tmp")
        temp.write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(target)

    print(f"START {args.dataset}: {len(indices)} frames, {len(variant_names)} variants, {args.severities}, repeat {args.repeat}", flush=True)
    for pos, (i, sample, raw) in enumerate(zip(indices, samples, clouds)):
        row = {"index": i, "path": str(paths[i]), "geometry": {}}
        img = sample["image_color"].unsqueeze(0).cuda()
        lab = sample["label"].unsqueeze(0).cuda()
        gt = sample["label"].squeeze().numpy()
        for sev in args.severities:
            degraded = raw.copy()
            if sev > 0:
                corrupted = apply_sensor_missing(raw[2].copy(), bank, sev,
                    np.random.default_rng(args.corruption_seed + i), exclude_source=pos)
                degraded[:, (corrupted <= 0) & (raw[2] > 0)] = 0
            variants, stats = make_variants(degraded, args.shuffle_seed + i, ray_controls=not args.xyz_only)
            row["geometry"][f"sev{sev:g}"] = stats
            for name, arr in variants.items():
                db = torch.from_numpy(np.ascontiguousarray(arr)).float().unsqueeze(0).cuda()
                torch.manual_seed(args.clustering_seed)
                with torch.inference_mode():
                    pred, _ = clustering_features(net(img, lab, db).detach(), num_seeds=100)
                metric = multilabel_metrics(pred.squeeze().cpu().numpy(), gt)
                metric = metric[0] if isinstance(metric, tuple) else metric
                row[f"sev{sev:g}|{name}"] = {k: float(metric[k]) for k in METRICS}
        rows.append(row)
        if len(rows) % 5 == 0 or len(rows) == len(indices):
            save()
            elapsed = time.monotonic() - started
            print(f"PROGRESS {len(rows)}/{len(indices)} elapsed={elapsed:.1f}s eta={elapsed / len(rows) * (len(indices)-len(rows)):.1f}s", flush=True)
    save(complete=True)
    print(f"COMPLETE {out_path}", flush=True)


if __name__ == "__main__":
    main()
