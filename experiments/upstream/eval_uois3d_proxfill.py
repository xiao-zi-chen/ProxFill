"""Evaluate official UOIS-Net-3D (DSN TOD + RRN OID) with fixed tau=8."""
from __future__ import annotations
import locations as loc

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path[:0] = [str(loc.UOIS), str(loc.UCN/"lib"), str(loc.UCN)]
from proxfill.corruption import apply_sensor_missing, build_shape_bank
from proxfill import proxfill as gated_fill
from src import segmentation, data_augmentation
from fcn.config import cfg
from locations import cfg_from_file
from datasets.ocid_object import OCIDObject
from datasets.osd_object import OSDObject
from utils.evaluation import multilabel_metrics

METRICS = ("Objects Precision", "Objects Recall", "Objects F-measure",
           "Boundary Precision", "Boundary Recall", "Boundary F-measure",
           "obj_detected_075_percentage")
DSN_CONFIG = dict(feature_dim=64, max_GMS_iters=10, epsilon=0.05, sigma=0.02,
                  num_seeds=200, subsample_factor=5, min_pixels_thresh=500, tau=15.)
RRN_CONFIG = dict(feature_dim=64, img_H=224, img_W=224, use_coordconv=False)
UOIS_CONFIG = dict(padding_percentage=0.25, use_open_close_morphology=True,
                   open_close_morphology_ksize=9, use_largest_connected_component=True,
                   final_close_morphology=False)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["osd", "ocid"], required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--count", type=int, default=111)
    ap.add_argument("--severities", type=float, nargs="+", default=[0, 0.2])
    ap.add_argument("--taus", type=float, nargs="+", default=[0, 8, 1e9])
    ap.add_argument("--seed", type=int, default=20260917)
    ap.add_argument("--seed-base", type=int, default=20260831)
    ap.add_argument("--weights-root", default="data/uoisnet3d")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    # Multiple detached queues may become ready at once; serialize each result.
    import fcntl
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output_lock = output.with_suffix(".lock").open("a")
    fcntl.flock(output_lock, fcntl.LOCK_EX)
    if output.exists():
        existing = json.loads(output.read_text())
        if existing.get("complete") and all(existing["protocol"][key] == getattr(args, key)
                for key in ("dataset", "count", "severities", "taus", "seed", "seed_base")):
            print(f"ALREADY COMPLETE {output}", flush=True)
            return
        raise FileExistsError(f"Existing result has a different protocol: {output}")
    torch.set_num_threads(4)
    root = Path(args.weights_root)
    dsn = next(root.rglob("DepthSeedingNetwork_3D_TOD_checkpoint.pth"))
    rrn = next(root.rglob("RRN_OID_checkpoint.pth"))
    net = segmentation.UOISNet3D(UOIS_CONFIG, str(dsn), DSN_CONFIG, str(rrn), RRN_CONFIG)
    cfg_from_file(str(loc.CONFIG))
    cfg.MODE = "TEST"
    osd = args.dataset == "osd"
    ds = OSDObject("test", osd_object_path=args.dataset_root) if osd else OCIDObject("test", ocid_object_path=args.dataset_root)
    paths = ds.image_files if osd else ds.image_paths
    pool = [i for i, p in enumerate(paths) if osd or "ARID20" in str(p) or "YCB10" in str(p)]
    indices = [pool[i] for i in np.linspace(0, len(pool)-1, min(args.count, len(pool)), dtype=int)]
    samples = [ds[i] for i in indices]
    clouds = [s["depth"].numpy().copy() for s in samples]
    signs = []
    for xyz in clouds:
        valid = xyz[2] > 0
        yy = np.indices(xyz.shape[1:])[0][valid]
        yz = xyz[1, valid] / xyz[2, valid]
        slope = np.polyfit(yz, yy, 1)[0]
        sign = -1 if slope > 0 else 1
        xyz[1] *= sign
        signs.append(sign)
    assert len(set(signs)) == 1, "Mixed camera-coordinate conventions"
    bank = build_shape_bank([c[2] for c in clouds])
    protocol = dict(vars(args), indices=indices, dsn_config=DSN_CONFIG,
                    rrn_config=RRN_CONFIG, uois_config=UOIS_CONFIG,
                    dsn_checkpoint_sha256=digest(dsn), rrn_checkpoint_sha256=digest(rrn),
                    script_sha256=digest(__file__), source_sha256=digest(segmentation.__file__),
                    y_coordinate_multiplier=signs[0], rgb="RGB, official ImageNet mean/std",
                    depth_units="meters; camera x-right/y-up/z-forward",
                    no_additional_depth_filter=True, torch_version=torch.__version__,
                    selection="tau=8 inherited from OCID ARID10; OSD and ARID20/YCB10 held out")
    rows = []
    started = time.monotonic()

    def save(complete=False):
        keys = [k for k in rows[0] if "|" in k] if rows else []
        summary = {k: {m: float(np.mean([r[k][m] for r in rows])) for m in METRICS} for k in keys}
        doc = {"complete": complete, "protocol": protocol, "rows": rows, "summary": summary,
               "elapsed_seconds": time.monotonic()-started}
        target = output if complete else output.with_suffix(".partial.json")
        temp = target.with_suffix(target.suffix + ".tmp")
        temp.write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(target)

    print(f"START {args.dataset} {len(indices)} frames, Y multiplier {signs[0]}", flush=True)
    for pos, (i, sample, xyz) in enumerate(zip(indices, samples, clouds)):
        # Read RGB directly from the dataset path; annotations are never model inputs.
        bgr = cv2.imread(str(paths[i]))
        if bgr is None:
            raise RuntimeError(f"Cannot read RGB image {paths[i]}")
        rgb = data_augmentation.standardize_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        rgb_tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0)
        gt = sample["label"].squeeze().numpy()
        row = {"index": i, "path": str(paths[i])}
        for sev in args.severities:
            raw = xyz.copy()
            if sev > 0:
                corrupt = apply_sensor_missing(xyz[2].copy(), bank, sev,
                    np.random.default_rng(args.seed_base+i), exclude_source=pos)
                raw[:, (corrupt <= 0) & (xyz[2] > 0)] = 0
            for tau in args.taus:
                arr = gated_fill(raw, tau)
                torch.manual_seed(args.seed)
                np.random.seed(args.seed)
                random.seed(args.seed)
                batch = {"rgb": rgb_tensor.clone(), "xyz": torch.from_numpy(np.ascontiguousarray(arr)).float().unsqueeze(0)}
                with torch.inference_mode():
                    _, _, initial, final = net.run_on_batch(batch)
                for stage, pred in [("dsn_imp", initial), ("uois3d_oid", final)]:
                    metric = multilabel_metrics(pred.squeeze().cpu().numpy(), gt)
                    metric = metric[0] if isinstance(metric, tuple) else metric
                    row[f"sev{sev:g}|tau{tau:g}|{stage}"] = {m: float(metric[m]) for m in METRICS}
        rows.append(row)
        if len(rows) % 5 == 0 or len(rows) == len(indices):
            save()
            elapsed = time.monotonic()-started
            print(f"PROGRESS {len(rows)}/{len(indices)} elapsed={elapsed:.1f}s eta={elapsed/len(rows)*(len(indices)-len(rows)):.1f}s", flush=True)
    save(True)
    print(f"COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
