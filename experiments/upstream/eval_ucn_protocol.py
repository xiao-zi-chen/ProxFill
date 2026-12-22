"""Compare i.i.d. and empirical corruption with both filter settings."""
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


from proxfill.corruption import apply_sensor_missing, build_shape_bank


def nearest_fill(arr):
    """Replace each invalid point with its nearest valid neighbour's XYZ."""
    invalid = arr[2] <= 0
    if not invalid.any() or invalid.all():
        return arr
    _, idx = cv2.distanceTransformWithLabels(invalid.astype(np.uint8), cv2.DIST_L2, 5,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(~invalid)
    lut = np.zeros(int(idx.max()) + 1, dtype=np.int64)
    lut[idx[~invalid]] = np.arange(ys.size)
    src = lut[idx[invalid]]
    out = arr.copy()
    for ch in range(3):
        out[ch][invalid] = arr[ch][ys[src], xs[src]]
    return out


def add_missing(arr, model, severity, bank, rng, exclude):
    """Invalidate an extra `severity` of the valid pixels, zeroing all three XYZ channels."""
    if model == "none" or severity <= 0:
        return arr
    valid = arr[2] > 0
    if model == "iid":
        drop = valid & (rng.random(valid.shape) < severity)
    else:
        corrupted = apply_sensor_missing(arr[2].copy(), bank, severity, rng,
                                         exclude_source=exclude)
        drop = valid & (corrupted <= 0)
    out = arr.copy()
    out[:, drop] = 0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["osd", "ocid"], required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--stratified-count", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--severities", type=float, nargs="+", default=[0.05, 0.10, 0.20])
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
    net = networks.seg_resnet34_8s_embedding(ds.num_classes, cfg.TRAIN.NUM_UNITS,
                                             ck).cuda().eval()

    total = len(ds.image_files if is_osd else ds.image_paths)
    if args.stratified_count:
        indices = sorted(set(np.linspace(0, total - 1, args.stratified_count,
                                         dtype=int).tolist()))
    else:
        indices = list(range(min(args.limit or total, total)))

    samples = [ds[i] for i in indices]
    depths = [s["depth"].numpy() for s in samples]
    bank = build_shape_bank([d[2] for d in depths])
    print(f"{args.dataset}: {len(indices)} images, shape bank = {len(bank[0])} components",
          flush=True)

    def run(sample, arr, use_filter):
        depth = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.float32)
        img = sample["image_color"].unsqueeze(0).cuda()
        lab = sample["label"].unsqueeze(0).cuda()
        db = depth.unsqueeze(0).cuda()
        with torch.inference_mode():
            out, _ = clustering_features(net(img, lab, db).detach(), num_seeds=100)
            if use_filter:
                out = filter_labels_depth(out, db, 0.8 if is_osd else 0.5)
        pred = out.squeeze().cpu().numpy()
        gt = lab.squeeze().cpu().numpy()
        metrics = multilabel_metrics(pred, gt)
        metrics = metrics[0] if isinstance(metrics, tuple) else metrics
        return {k: float(v) for k, v in metrics.items()}

    conditions = [("none", 0.0)] + [(m, s) for s in args.severities
                                    for m in ("iid", "sensor")]
    rows = []
    for pos, (sample, raw) in enumerate(zip(samples, depths)):
        started = time.perf_counter()
        entry = {"index": indices[pos], "native_invalid": float((raw[2] <= 0).mean())}
        for model, severity in conditions:
            rng = np.random.default_rng(20260831 + indices[pos])
            corrupted = add_missing(raw, model, severity, bank, rng, exclude=pos)
            for handling, arr in (("zeros", corrupted),
                                  ("fill", nearest_fill(corrupted.copy()))):
                for use_filter in (True, False):
                    tag = f"{model}@{severity:g}|{handling}|filter={'on' if use_filter else 'off'}"
                    entry[tag] = run(sample, arr, use_filter)
        entry["elapsed_sec"] = time.perf_counter() - started
        rows.append(entry)
        if len(rows) % 20 == 0:
            print(f"  {len(rows)}/{len(indices)}", flush=True)

    keys = [k for k in rows[0] if "|" in k]
    summary = {k: {m: float(np.mean([r[k][m] for r in rows])) for m in rows[0][keys[0]]}
               for k in keys}
    Path(args.output).write_text(json.dumps({
        "protocol": {"method": "UCN official checkpoint", "dataset": args.dataset,
                     "indices": indices, "severities": args.severities,
                     "seed_base": 20260831,
                     "corruption_models": ["none", "iid", "sensor-calibrated"],
                     "invalid_handling": ["zeros", "nearest-valid fill"],
                     "note": "fill is training-free; no parameter or architecture change"},
        "summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    print(f"\n{args.dataset.upper()} ({len(rows)} images) -- Object-F / Boundary-F")
    header = f"{'condition':<16}{'zeros+filt':>15}{'zeros-filt':>15}{'fill+filt':>15}{'fill-filt':>15}"
    print(header)
    for model, severity in conditions:
        cells = []
        for handling in ("zeros", "fill"):
            for flag in ("on", "off"):
                s = summary[f"{model}@{severity:g}|{handling}|filter={flag}"]
                cells.append(f"{s['Objects F-measure'] * 100:.2f}/{s['Boundary F-measure'] * 100:.2f}")
        print(f"{model + '@' + format(severity, 'g'):<16}" + "".join(f"{c:>15}" for c in cells))


if __name__ == "__main__":
    main()
