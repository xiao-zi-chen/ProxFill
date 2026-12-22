"""Utility labels for a per-hole fill decision, measured on the actual segmentation metric."""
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

FEATURES = [
    "area_frac",             # component pixels / frame
    "log_area",
    "max_dist_to_valid",     # deepest point of the hole, in px -- what tau thresholds
    "mean_dist_to_valid",
    "aspect",
    "solidity",              # area / convex-hull area; ragged holes follow object outlines
    "border_touch",          # fraction of the component on the frame edge
    "rim_depth_spread",      # p95-p5 of valid depth around the rim, over the frame depth range
    "rim_depth_gap",         # largest jump between sorted rim depths: does the hole bridge surfaces?
    "rim_valid_frac",        # fraction of the rim that has a valid return at all
    "rgb_std",               # texture inside the hole; flat regions are usually background
    "centre_offset",         # distance of the centroid from the image centre, normalised
]


def components(invalid):
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        invalid.astype(np.uint8), 8)
    return count, labels, stats, centroids


def component_features(labels, index, stats, centroid, xyz, rgb, dist):
    mask = labels == index
    ys, xs = np.nonzero(mask)
    height, width = mask.shape
    area = float(ys.size)
    x, y, w, h = stats[index, :4]
    hull_area = float(w * h) or 1.0

    rim = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~mask
    rim_valid = rim & (xyz[2] > 0)
    depth_frame = xyz[2][xyz[2] > 0]
    frame_range = float(depth_frame.max() - depth_frame.min()) if depth_frame.size else 1.0
    frame_range = max(frame_range, 1e-6)
    if rim_valid.sum() >= 8:
        rim_depths = np.sort(xyz[2][rim_valid])
        spread = float(rim_depths[-1] - rim_depths[0]) / frame_range
        # the largest gap in the sorted rim depths: one surface -> small, two surfaces -> large
        gap = float(np.max(np.diff(rim_depths))) / frame_range if rim_depths.size > 1 else 0.0
    else:
        spread = gap = 0.0

    border = float((ys == 0).sum() + (ys == height - 1).sum()
                   + (xs == 0).sum() + (xs == width - 1).sum())
    patch = rgb[:, ys, xs] if rgb is not None else np.zeros((3, ys.size))
    return {
        "area_frac": area / (height * width),
        "log_area": float(np.log1p(area)) / 10.0,
        "max_dist_to_valid": float(dist[mask].max()) / 50.0,
        "mean_dist_to_valid": float(dist[mask].mean()) / 50.0,
        "aspect": max(w, h) / max(min(w, h), 1),
        "solidity": area / hull_area,
        "border_touch": border / area,
        "rim_depth_spread": spread,
        "rim_depth_gap": gap,
        "rim_valid_frac": float(rim_valid.sum() / max(rim.sum(), 1)),
        "rgb_std": float(patch.std()),
        "centre_offset": float(np.hypot(centroid[1] - height / 2, centroid[0] - width / 2)
                               / np.hypot(height / 2, width / 2)),
    }


def fill_selected(xyz, labels, keep_ids, dist_idx):
    """Nearest-valid fill restricted to the chosen components."""
    out = xyz.copy()
    if not keep_ids:
        return out
    target = np.isin(labels, list(keep_ids))
    if not target.any():
        return out
    ys, xs, lut, idx = dist_idx
    src = lut[idx[target]]
    for channel in range(3):
        out[channel][target] = xyz[channel][ys[src], xs[src]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root",
                    default="data/OCID-dataset")
    ap.add_argument("--scene", default="ARID10")
    ap.add_argument("--count", type=int, default=150)
    ap.add_argument("--severities", type=float, nargs="+", default=[0.0, 0.10, 0.20])
    ap.add_argument("--tau", type=float, default=8.0)
    ap.add_argument("--min-area", type=int, default=16)
    ap.add_argument("--max-components", type=int, default=25,
                    help="largest components per frame, by area; the rest keep the tau default")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    sys.path[:0] = [str(loc.UCN/"lib"), str(loc.UCN)]
    from fcn.config import cfg
    from locations import cfg_from_file
    from datasets.ocid_object import OCIDObject
    from fcn.test_dataset import clustering_features, filter_labels_depth
    from utils.evaluation import multilabel_metrics
    import networks

    cfg_from_file(str(loc.CONFIG))
    cfg.MODE = "TEST"
    cfg.gpu_id = 0
    cfg.device = torch.device("cuda:0")
    ds = OCIDObject("test", ocid_object_path=args.dataset_root)
    ck = torch.load(str(loc.WEIGHTS),
                    map_location="cpu")
    if isinstance(ck, dict) and "model" in ck:
        ck = ck["model"]
    net = networks.seg_resnet34_8s_embedding(ds.num_classes, cfg.TRAIN.NUM_UNITS, ck).cuda().eval()

    pool = [i for i, p in enumerate(ds.image_paths) if args.scene in str(p)]
    indices = [pool[i] for i in np.linspace(0, len(pool) - 1,
                                            min(args.count, len(pool)), dtype=int)]
    samples = [ds[i] for i in indices]
    clouds = [s["depth"].numpy() for s in samples]
    bank = build_shape_bank([c[2] for c in clouds])
    print(f"{args.scene}: {len(indices)} frames, bank {len(bank[0])}", flush=True)

    def segment(sample, arr):
        depth = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.float32)
        img = sample["image_color"].unsqueeze(0).cuda()
        lab = sample["label"].unsqueeze(0).cuda()
        db = depth.unsqueeze(0).cuda()
        with torch.inference_mode():
            out, _ = clustering_features(net(img, lab, db).detach(), num_seeds=100)
            out = filter_labels_depth(out, db, 0.5)
        m = multilabel_metrics(out.squeeze().cpu().numpy(), lab.squeeze().cpu().numpy())
        return float((m[0] if isinstance(m, tuple) else m)["Objects F-measure"])

    records, started = [], time.perf_counter()
    for pos, (sample, raw) in enumerate(zip(samples, clouds)):
        colour = sample["image_color"].numpy()
        for severity in args.severities:
            if severity <= 0:
                degraded = raw
            else:
                rng = np.random.default_rng(20260831 + indices[pos])
                corrupted = apply_sensor_missing(raw[2].copy(), bank, severity, rng,
                                                 exclude_source=pos)
                degraded = raw.copy()
                degraded[:, (corrupted <= 0) & (raw[2] > 0)] = 0

            invalid = degraded[2] <= 0
            if not invalid.any() or invalid.all():
                continue
            count, labels, stats, centroids = components(invalid)
            dist, idx = cv2.distanceTransformWithLabels(invalid.astype(np.uint8), cv2.DIST_L2, 5,
                                                        labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(~invalid)
            lut = np.zeros(int(idx.max()) + 1, dtype=np.int64)
            lut[idx[~invalid]] = np.arange(ys.size)
            dist_idx = (ys, xs, lut, idx)

            order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
            chosen = [int(i) for i in order
                      if stats[i, cv2.CC_STAT_AREA] >= args.min_area][:args.max_components]
            if not chosen:
                continue
            # tau=8 default decision for every component
            default = {int(i) for i in range(1, count)
                       if dist[labels == i].max() <= args.tau}
            base_score = segment(sample, fill_selected(degraded, labels, default, dist_idx))

            for comp in chosen:
                flipped = set(default)
                flipped.discard(comp) if comp in default else flipped.add(comp)
                score = segment(sample, fill_selected(degraded, labels, flipped, dist_idx))
                filled_in_default = comp in default
                # utility of FILLING this component, whichever way the default went
                delta = (base_score - score) if filled_in_default else (score - base_score)
                records.append({
                    "index": indices[pos], "severity": severity, "component": comp,
                    "features": component_features(labels, comp, stats, centroids[comp],
                                                   degraded, colour, dist),
                    "fill_utility": float(delta),
                    "tau_default_fills": bool(filled_in_default),
                })
        if (pos + 1) % 10 == 0:
            print(f"  {pos + 1}/{len(indices)} frames, {len(records)} components, "
                  f"{(time.perf_counter() - started) / 60:.1f} min", flush=True)

    deltas = np.array([r["fill_utility"] for r in records])
    Path(args.output).write_text(json.dumps({
        "protocol": {"scene": args.scene, "indices": indices, "severities": args.severities,
                     "tau_default": args.tau, "feature_names": FEATURES,
                     "label": "change in Object-F from filling this component, "
                              "holding the tau=8 decision for all others"},
        "records": records}, indent=2), encoding="utf-8")
    print(f"\n{len(records)} components from {len(indices)} frames "
          f"in {(time.perf_counter() - started) / 60:.1f} min")
    print(f"fill utility: mean {deltas.mean() * 100:+.3f} pp, "
          f"positive {np.mean(deltas > 0):.1%}, |delta| > 0.5pp on {np.mean(np.abs(deltas) > 0.005):.1%}")
    print(f">>> wrote {args.output}")


if __name__ == "__main__":
    main()
