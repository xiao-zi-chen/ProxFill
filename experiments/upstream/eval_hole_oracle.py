"""Ceiling for any per-hole fill decision: what a perfect gate would score."""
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


def scene_of(path):
    text = str(path)
    return "ARID10" if "ARID10" in text else ("ARID20" if "ARID20" in text else "YCB10")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["osd", "ocid"], required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--scene-filter", choices=["ARID10", "held_out"])
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--tau", type=float, default=8.0)
    ap.add_argument("--severities", type=float, nargs="+", default=[0.0, 0.20])
    ap.add_argument("--min-area", type=int, default=16)
    ap.add_argument("--max-components", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=2)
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
    threshold = 0.8 if is_osd else 0.5

    def segment(sample, arr):
        depth = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.float32)
        img = sample["image_color"].unsqueeze(0).cuda()
        lab = sample["label"].unsqueeze(0).cuda()
        db = depth.unsqueeze(0).cuda()
        with torch.inference_mode():
            out, _ = clustering_features(net(img, lab, db).detach(), num_seeds=100)
            out = filter_labels_depth(out, db, threshold)
        m = multilabel_metrics(out.squeeze().cpu().numpy(), lab.squeeze().cpu().numpy())
        m = m[0] if isinstance(m, tuple) else m
        return float(m["Objects F-measure"]), float(m["Boundary F-measure"])

    rows, started = [], time.perf_counter()
    for pos, (sample, raw) in enumerate(zip(samples, clouds)):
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

            invalid = degraded[2] <= 0
            if not invalid.any() or invalid.all():
                continue
            count, labels, stats, _ = cv2.connectedComponentsWithStats(invalid.astype(np.uint8), 8)
            dist, idx = cv2.distanceTransformWithLabels(invalid.astype(np.uint8), cv2.DIST_L2, 5,
                                                        labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(~invalid)
            lut = np.zeros(int(idx.max()) + 1, dtype=np.int64)
            lut[idx[~invalid]] = np.arange(ys.size)

            def render(keep_ids):
                out = degraded.copy()
                if not keep_ids:
                    return out
                target = np.isin(labels, list(keep_ids))
                if not target.any():
                    return out
                src = lut[idx[target]]
                for channel in range(3):
                    out[channel][target] = degraded[channel][ys[src], xs[src]]
                return out

            decision = {int(i) for i in range(1, count) if dist[labels == i].max() <= args.tau}
            tau_score = segment(sample, render(decision))
            candidates = [int(i) for i in np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
                          if stats[i, cv2.CC_STAT_AREA] >= args.min_area][:args.max_components]

            best = tau_score
            for _ in range(args.rounds):
                improved = False
                for comp in candidates:
                    trial = set(decision)
                    trial.discard(comp) if comp in decision else trial.add(comp)
                    score = segment(sample, render(trial))
                    if score[0] > best[0] + 1e-9:
                        decision, best, improved = trial, score, True
                if not improved:
                    break
            entry[f"sev{severity:g}"] = {"tau": tau_score, "oracle": best,
                                         "flips": len(candidates)}
        rows.append(entry)
        if len(rows) % 20 == 0:
            print(f"  {len(rows)}/{len(indices)}  {(time.perf_counter() - started) / 60:.1f} min",
                  flush=True)

    Path(args.output).write_text(json.dumps(
        {"protocol": {"dataset": args.dataset, "scene_filter": args.scene_filter,
                      "indices": indices, "tau": args.tau, "severities": args.severities,
                      "note": "greedy GT-dependent per-hole ceiling; NOT a method score"},
         "rows": rows}, indent=2), encoding="utf-8")

    print(f"\n{args.dataset.upper()}/{args.scene_filter or 'all'} ({len(rows)} frames) "
          f"-- Object-F / Boundary-F")
    for severity in args.severities:
        vals = [r[f"sev{severity:g}"] for r in rows if f"sev{severity:g}" in r]
        tau_o = np.mean([v["tau"][0] for v in vals]) * 100
        tau_b = np.mean([v["tau"][1] for v in vals]) * 100
        orc_o = np.mean([v["oracle"][0] for v in vals]) * 100
        orc_b = np.mean([v["oracle"][1] for v in vals]) * 100
        print(f"  sev {severity:<5g}  tau=8 {tau_o:.2f}/{tau_b:.2f}   "
              f"per-hole oracle {orc_o:.2f}/{orc_b:.2f}   headroom {orc_o - tau_o:+.2f} pp")


if __name__ == "__main__":
    main()
