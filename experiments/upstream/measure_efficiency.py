"""Measure individual UCN stages with device synchronization."""
from __future__ import annotations
import locations as loc

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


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


def timed(fn, repeats, warmup=3):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.mean(samples), statistics.stdev(samples) if len(samples) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root",
                    default="data/osd")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--tau", type=float, default=8.0)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    sys.path[:0] = [str(loc.UCN/"lib"), str(loc.UCN)]
    from fcn.config import cfg
    from locations import cfg_from_file
    from datasets.osd_object import OSDObject
    from fcn.test_dataset import clustering_features, filter_labels_depth
    import networks

    cfg_from_file(str(loc.CONFIG))
    cfg.MODE = "TEST"
    cfg.gpu_id = 0
    cfg.device = torch.device("cuda:0")
    ds = OSDObject("test", osd_object_path=args.dataset_root)
    ck = torch.load(str(loc.WEIGHTS),
                    map_location="cpu")
    if isinstance(ck, dict) and "model" in ck:
        ck = ck["model"]
    net = networks.seg_resnet34_8s_embedding(ds.num_classes, cfg.TRAIN.NUM_UNITS, ck).cuda().eval()
    params = sum(p.numel() for p in net.parameters())

    stages = {"gated_fill (CPU)": [], "backbone forward": [],
              "mean-shift clustering": [], "depth-validity filter": []}
    for i in range(min(args.frames, len(ds.image_files))):
        sample = ds[i]
        raw = sample["depth"].numpy()
        img = sample["image_color"].unsqueeze(0).cuda()
        lab = sample["label"].unsqueeze(0).cuda()

        mean, _ = timed(lambda: gated_fill(raw, args.tau), args.repeats)
        stages["gated_fill (CPU)"].append(mean)

        filled = gated_fill(raw, args.tau)
        db = torch.from_numpy(np.ascontiguousarray(filled)).float().unsqueeze(0).cuda()

        def forward():
            with torch.inference_mode():
                return net(img, lab, db).detach()

        mean, _ = timed(forward, args.repeats)
        stages["backbone forward"].append(mean)

        features = forward()
        mean, _ = timed(lambda: clustering_features(features, num_seeds=100), args.repeats)
        stages["mean-shift clustering"].append(mean)

        out, _ = clustering_features(features, num_seeds=100)
        mean, _ = timed(lambda: filter_labels_depth(out.clone(), db, 0.8), args.repeats)
        stages["depth-validity filter"].append(mean)

    report = {"frames": min(args.frames, len(ds.image_files)), "repeats": args.repeats,
              "tau": args.tau, "backbone_parameters": params,
              "added_parameters": 0,
              "reference_added_parameters": {"MADE (ruled out)": 108196},
              "stages_ms": {k: {"mean": statistics.mean(v), "std": statistics.stdev(v)}
                            for k, v in stages.items()}}
    total = sum(statistics.mean(v) for k, v in stages.items() if k != "gated_fill (CPU)")
    fill = statistics.mean(stages["gated_fill (CPU)"])
    report["pipeline_ms_without_fill"] = total
    report["fill_overhead_fraction"] = fill / total if total else float("nan")

    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"UCN backbone: {params:,} parameters; gated fill adds 0\n")
    print(f"{'stage':<26}{'ms':>10}{'std':>8}")
    for name, values in stages.items():
        print(f"{name:<26}{statistics.mean(values):>10.2f}{statistics.stdev(values):>8.2f}")
    print(f"\npipeline without the fill: {total:.2f} ms")
    print(f"gated fill overhead: {fill:.2f} ms = {fill / total:.1%} of the pipeline")
    print(f">>> wrote {args.output}")


if __name__ == "__main__":
    main()
