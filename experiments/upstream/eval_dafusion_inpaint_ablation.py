"""The controlled version of the central claim: is DA-Fusion's robustness the inpainting?"""
from __future__ import annotations
import locations as loc

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


from proxfill.corruption import apply_sensor_missing, build_shape_bank


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default="external/DA-Fusion/dafusion")
    ap.add_argument("--dataset", choices=["osd", "ocid"], required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--weights",
                    default="data/checkpoints/"
                            "dafusion/pilot10000/model_final.pth")
    ap.add_argument("--count", type=int, default=111)
    ap.add_argument("--stratified-count", type=int)
    ap.add_argument("--severities", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.20])
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    os.environ.setdefault("WANDB_MODE", "disabled")
    sys.path.insert(0, args.repo)
    from detectron2.config import get_cfg
    import dafusion  # noqa: F401
    from dafusion.config import add_dafusion_config
    from dafusion.engine.predictor import DAFusionPredictor
    from dafusion.eval import benchmark
    from dafusion.eval import compute_PRF
    from dafusion.eval import post_process as pp

    config = args.config or f"{args.repo}/configs/dafusion_rgbd_uoais.yaml"
    items = benchmark.LISTERS[args.dataset](benchmark.DATASET_PATHS[args.dataset])
    if args.stratified_count:
        indices = sorted(set(np.linspace(0, len(items) - 1, args.stratified_count,
                                         dtype=int).tolist()))
    else:
        indices = list(range(min(args.count, len(items))))
    w, h = benchmark.DATASET_WH.get(args.dataset, (benchmark.W, benchmark.H))
    score_thresh = benchmark.DATASET_SCORE_THRESH.get(args.dataset, benchmark.SCORE_THRESHOLD)
    filter_thresh = benchmark.DEPTH_FILTER_THRESH.get(args.dataset, 0.8)

    raw_depths = [imageio.imread(items[i][1]).astype(np.float32) for i in indices]
    bank = build_shape_bank(raw_depths)
    print(f"{args.dataset}: {len(indices)} frames, bank {len(bank[0])}", flush=True)

    def build_predictor():
        cfg = get_cfg()
        add_dafusion_config(cfg)
        cfg.merge_from_file(config)
        cfg.MODEL.WEIGHTS = args.weights
        cfg.INPUT.INPUT_TYPE = "rgbd"
        cfg.MODEL.DAFUSION.INPUT_TYPE = "rgbd"
        cfg.freeze()
        return DAFusionPredictor(cfg, dataset=args.dataset)

    rows, started = [], time.perf_counter()
    # The predictor reads DAFUSION_INPAINT at call time, so one instance serves both settings.
    predictor = build_predictor()

    for pos, index in enumerate(indices):
        item = items[index]
        rgb = cv2.resize(cv2.imread(item[0]), (w, h))
        anno = cv2.resize(imageio.imread(item[2]), (w, h), interpolation=cv2.INTER_NEAREST)
        bg = (benchmark.OCID_BG[item[3]] if args.dataset == "ocid"
              else [benchmark.BACKGROUND_LABEL])
        anno = np.where(np.isin(anno, bg), 0, anno)
        entry = {"index": index, "gt_instances": int(len(np.unique(anno)) - 1)}

        for severity in args.severities:
            base = raw_depths[pos]
            if severity <= 0:
                degraded = base
            else:
                degraded = apply_sensor_missing(
                    base.copy(), bank, severity,
                    np.random.default_rng(20260831 + index), exclude_source=pos)
            for inpaint in ("on", "off"):
                os.environ["DAFUSION_INPAINT"] = inpaint
                instances = predictor(rgb, degraded)
                keep = instances.scores > score_thresh
                masks = instances.pred_masks[keep].numpy().astype(np.uint8)
                boxes = (instances.pred_boxes.tensor[keep].numpy()
                         if instances.has("pred_boxes") else np.zeros((len(masks), 4), np.float32))
                masks, boxes = pp.post_image_process(masks, boxes, w, h, rgb)
                for use_filter in (True, False):
                    kept = (benchmark._depth_validity_filter(masks, args.dataset, degraded, h, w)
                            if use_filter else masks)
                    pred = np.zeros_like(anno)
                    for j, mask in enumerate(kept):
                        pred[mask > 0] = j + 1
                    metrics, _ = compute_PRF.multilabel_metrics(pred, anno, rgb, rgb,
                                                               return_assign=True)
                    tag = (f"sev{severity:g}|inpaint={inpaint}"
                           f"|filter={'on' if use_filter else 'off'}")
                    entry[tag] = {k: float(v) for k, v in metrics.items()}
                    entry[tag]["n_pred"] = int(len(kept))
        rows.append(entry)
        if len(rows) % 20 == 0:
            print(f"  {len(rows)}/{len(indices)}  "
                  f"{(time.perf_counter() - started) / 60:.1f} min", flush=True)

    keys = [k for k in rows[0] if "|" in k]
    summary = {k: {m: float(np.mean([r[k][m] for r in rows])) for m in rows[0][keys[0]]}
               for k in keys}
    Path(args.output).write_text(json.dumps({
        "protocol": {"method": "DA-Fusion pilot10000 (reimplemented/retrained)",
                     "dataset": args.dataset, "indices": indices, "weights": args.weights,
                     "severities": args.severities, "seed_base": 20260831,
                     "corruption": "sensor-calibrated generator on raw mm depth",
                     "ablated": "DAFUSION_INPAINT (engine/predictor.py) and the "
                                "depth-validity foreground filter",
                     "filter_threshold": filter_thresh},
        "summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    print(f"\nDA-Fusion {args.dataset.upper()} ({len(rows)} frames) -- Object-F / Boundary-F")
    print(f"{'severity':<12}" + "".join(
        f"{'inp=' + i + ' f=' + f:>18}" for i in ("on", "off") for f in ("on", "off")))
    for severity in args.severities:
        cells = []
        for inpaint in ("on", "off"):
            for flag in ("on", "off"):
                s = summary[f"sev{severity:g}|inpaint={inpaint}|filter={flag}"]
                cells.append(f"{s['Objects F-measure'] * 100:.2f}/"
                             f"{s['Boundary F-measure'] * 100:.2f}")
        print(f"{format(severity, 'g'):<12}" + "".join(f"{c:>18}" for c in cells))


if __name__ == "__main__":
    main()
