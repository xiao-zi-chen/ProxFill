"""Evaluate MADE and three frozen-input baselines."""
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
from frontend import MADE, frontend_inputs


def gated_fill(arr, tau):
    invalid = arr[2] <= 0
    if not invalid.any() or invalid.all() or tau <= 0:
        return arr.copy()
    dist, idx = cv2.distanceTransformWithLabels(invalid.astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    target = invalid & (dist <= tau)
    if not target.any():
        return arr.copy()
    ys, xs = np.nonzero(~invalid)
    lut = np.zeros(int(idx.max()) + 1, dtype=np.int64)
    lut[idx[~invalid]] = np.arange(ys.size)
    src = lut[idx[target]]
    out = arr.copy()
    for channel in range(3):
        out[channel][target] = arr[channel][ys[src], xs[src]]
    return out


def scene_of(path):
    text = str(path)
    return "ARID10" if "ARID10" in text else ("ARID20" if "ARID20" in text else "YCB10")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["osd", "ocid"], required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--scene-filter", choices=["ARID10", "held_out"])
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--checkpoint", default="runs/made_arid10.pth")
    ap.add_argument("--tau", type=float, default=8.0)
    ap.add_argument("--conf-thresholds", type=float, nargs="+",
                    default=[0.0, 0.2, 0.4, 0.6, 0.8])
    ap.add_argument("--severities", type=float, nargs="+", default=[0.0, 0.20])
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

    bundle = torch.load(args.checkpoint, map_location="cpu")
    made = MADE().cuda().eval()
    made.load_state_dict(bundle["model"])
    print(f"MADE: {bundle['parameters']:,} params, fitted on {bundle['split']['fitted_on']}",
          flush=True)

    if is_osd:
        pool = list(range(len(ds.image_files)))
    else:
        want = ["ARID10"] if args.scene_filter == "ARID10" else ["ARID20", "YCB10"]
        pool = [i for i, p in enumerate(ds.image_paths) if scene_of(p) in want]
    indices = [pool[i] for i in np.linspace(0, len(pool) - 1,
                                            min(args.count, len(pool)), dtype=int)]
    samples = [ds[i] for i in indices]
    clouds = [s["depth"].numpy() for s in samples]
    bank = build_shape_bank([c[2] for c in clouds])

    def apply_made(arr, colour, threshold):
        stack, filled, validity, scale = frontend_inputs(arr, colour)
        with torch.inference_mode():
            predicted, confidence = made(
                torch.from_numpy(stack).unsqueeze(0).cuda(),
                torch.from_numpy(filled).unsqueeze(0).cuda(),
                torch.from_numpy(validity).view(1, 1, *validity.shape).cuda(),
                torch.tensor([[scale]]).view(1, 1, 1, 1).cuda())
        predicted = predicted.squeeze(0).cpu().numpy()
        keep = (confidence.squeeze().cpu().numpy() >= threshold) & (validity < 0.5)
        out = arr.copy()
        for channel in range(3):
            out[channel][keep] = predicted[channel][keep]
        return out

    def run(sample, arr):
        depth = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.float32)
        img = sample["image_color"].unsqueeze(0).cuda()
        lab = sample["label"].unsqueeze(0).cuda()
        db = depth.unsqueeze(0).cuda()
        with torch.inference_mode():
            out, _ = clustering_features(net(img, lab, db).detach(), num_seeds=100)
            out = filter_labels_depth(out, db, 0.8 if is_osd else 0.5)
        metrics = multilabel_metrics(out.squeeze().cpu().numpy(), lab.squeeze().cpu().numpy())
        return {k: float(v) for k, v in (metrics[0] if isinstance(metrics, tuple)
                                         else metrics).items()}

    rows = []
    started = time.perf_counter()
    for pos, (sample, raw) in enumerate(zip(samples, clouds)):
        colour = sample["image_color"].numpy()
        entry = {"index": indices[pos]}
        for severity in args.severities:
            if severity <= 0:
                degraded = raw
            else:
                rng = np.random.default_rng(20260831 + indices[pos])
                corrupted = apply_sensor_missing(raw[2].copy(), bank, severity, rng,
                                                 exclude_source=pos)
                degraded = raw.copy()
                degraded[:, (corrupted <= 0) & (raw[2] > 0)] = 0
            entry[f"sev{severity:g}|zeros"] = run(sample, degraded)
            entry[f"sev{severity:g}|fill"] = run(sample, gated_fill(degraded, float("inf")))
            entry[f"sev{severity:g}|gate{args.tau:g}"] = run(sample, gated_fill(degraded, args.tau))
            for threshold in args.conf_thresholds:
                entry[f"sev{severity:g}|made{threshold:g}"] = run(
                    sample, apply_made(degraded, colour, threshold))
        rows.append(entry)
        if len(rows) % 30 == 0:
            print(f"  {len(rows)}/{len(indices)}", flush=True)

    keys = [k for k in rows[0] if "|" in k]
    summary = {k: {m: float(np.mean([r[k][m] for r in rows])) for m in rows[0][keys[0]]}
               for k in keys}
    Path(args.output).write_text(json.dumps(
        {"protocol": {"dataset": args.dataset, "scene_filter": args.scene_filter,
                      "indices": indices, "severities": args.severities, "tau": args.tau,
                      "conf_thresholds": args.conf_thresholds,
                      "checkpoint": args.checkpoint,
                      "made_split": bundle["split"]},
         "summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    print(f"\n{args.dataset.upper()}/{args.scene_filter or 'all'} ({len(rows)} frames, "
          f"{(time.perf_counter() - started) / 60:.1f} min) -- Object-F / Boundary-F")
    variants = ["zeros", "fill", f"gate{args.tau:g}"] + \
               [f"made{t:g}" for t in args.conf_thresholds]
    print(f"{'variant':<12}" + "".join(f"{'sev ' + format(s, 'g'):>18}" for s in args.severities))
    for variant in variants:
        cells = []
        for severity in args.severities:
            s = summary[f"sev{severity:g}|{variant}"]
            cells.append(f"{s['Objects F-measure'] * 100:.2f}/{s['Boundary F-measure'] * 100:.2f}")
        print(f"{variant:<12}" + "".join(f"{c:>18}" for c in cells))


if __name__ == "__main__":
    main()
