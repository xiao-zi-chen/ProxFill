"""Evaluate XYZ filling with MSMFormer and optional crop refinement."""
from __future__ import annotations
import locations as loc

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


from proxfill.corruption import apply_sensor_missing, build_shape_bank

sys.path[:0] = [str(loc.MSM/"lib"), str(loc.MSM), str(loc.MSM/"MSMFormer")]
from fcn.config import cfg as legacy_cfg
from locations import cfg_from_file

# The legacy code does `from config import cfg`; alias it before meanshiftformer imports its
# own config module, exactly as run_msmformer_eval.py does.
sys.modules["config"] = importlib.import_module("fcn.config")
import meanshiftformer.modeling.pixel_decoder.msdeformattn  # noqa: F401,E402
from fcn.test_demo import get_predictor, get_predictor_crop  # noqa: E402
from fcn.test_utils import test_sample, test_sample_crop     # noqa: E402
from datasets import OCIDObject, OSDObject                   # noqa: E402

METRIC_KEYS = ["Objects Precision", "Objects Recall", "Objects F-measure",
               "Boundary Precision", "Boundary Recall", "Boundary F-measure",
               "obj_detected_075_percentage"]


from proxfill import proxfill as gated_fill


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["ocid", "osd"], required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--legacy-cfg", required=True)
    ap.add_argument("--model-cfg", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--crop-cfg")
    ap.add_argument("--crop-weights")
    ap.add_argument("--input-image", default="COLOR")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--taus", type=float, nargs="+", default=[0, 8, 1e9])
    ap.add_argument("--severities", type=float, nargs="+", default=[0.0, 0.10, 0.20])
    ap.add_argument("--seed-base", type=int, default=20260831)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    cfg_from_file(args.legacy_cfg)
    legacy_cfg.MODE = "TEST"
    legacy_cfg.gpu_id = 0
    legacy_cfg.device = torch.device("cuda:0")
    is_osd = args.dataset == "osd"
    dataset = (OSDObject("test", osd_object_path=args.dataset_root) if is_osd
               else OCIDObject("test", ocid_object_path=args.dataset_root))

    predictor, model_cfg = get_predictor(cfg_file=args.model_cfg, weight_path=args.weights,
                                         input_image=args.input_image)
    predictor_crop = None
    if args.crop_cfg:
        predictor_crop, _ = get_predictor_crop(cfg_file=args.crop_cfg,
                                               weight_path=args.crop_weights,
                                               input_image=args.input_image)

    total = min(args.limit or len(dataset), len(dataset))
    clouds = [dataset[i]["depth"].numpy() for i in range(total)]
    bank = build_shape_bank([c[2] for c in clouds])
    print(f"shape bank: {len(bank[0])} components", flush=True)
    rows = []
    for index in range(total):
        sample = dataset[index]
        raw = clouds[index]
        started = time.perf_counter()
        entry = {"index": index, "native_invalid": float((raw[2] <= 0).mean())}
        for severity in args.severities:
            if severity <= 0:
                degraded = raw
            else:
                corrupted = apply_sensor_missing(
                    raw[2].copy(), bank, severity,
                    np.random.default_rng(args.seed_base + index), exclude_source=index)
                degraded = raw.copy()
                degraded[:, (corrupted <= 0) & (raw[2] > 0)] = 0
            for tau in args.taus:
                handling = ("zeros" if tau == 0 else
                            ("fill" if tau > 1e8 else f"gate{tau:g}"))
                shot = dict(sample)
                shot["depth"] = torch.from_numpy(
                    np.ascontiguousarray(gated_fill(degraded.copy(), tau))).to(
                        sample["depth"].dtype)
                if predictor_crop is None:
                    base = test_sample(model_cfg, shot, predictor, visualization=False,
                                       topk=False, confident_score=0.7, low_threshold=0.4)
                    refined = None
                else:
                    base, refined = test_sample_crop(
                        model_cfg, shot, predictor, predictor_crop, visualization=False,
                        topk=False, confident_score=0.7, low_threshold=0.4)
                tag = f"sev{severity:g}|{handling}"
                entry[f"MSMFormer|{tag}"] = {k: float(v) for k, v in base.items()}
                if refined is not None:
                    entry[f"MSMFormer+|{tag}"] = {k: float(v) for k, v in refined.items()}
        torch.cuda.synchronize()
        entry["elapsed_sec"] = time.perf_counter() - started
        rows.append(entry)
        if len(rows) % 50 == 0:
            print(f"  {len(rows)}/{total}", flush=True)

    keys = [k for k in rows[0] if "|" in k]
    summary = {k: {m: float(np.mean([r[k][m] for r in rows])) for m in METRIC_KEYS}
               for k in keys}
    Path(args.output).write_text(json.dumps({
        "protocol": {"method": "MSMFormer official checkpoints", "dataset": args.dataset,
                     "images": len(rows), "weights": args.weights,
                     "crop_weights": args.crop_weights,
                     "invalid_handling": ["published input", "gated fill", "unconditional fill"],
                     "note": "training-free; only the depth tensor handed to the predictor changes"},
        "summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    print(f"\nMSMFormer {args.dataset.upper()} ({len(rows)} images, native invalid "
          f"{np.mean([r['native_invalid'] for r in rows]):.1%})")
    print(f"{'variant':<24}{'Obj-F':>9}{'Obj-P':>9}{'Obj-R':>9}{'Bnd-F':>9}{'F@75':>9}")
    for k in keys:
        s = summary[k]
        print(f"{k:<24}{s['Objects F-measure'] * 100:>9.2f}{s['Objects Precision'] * 100:>9.2f}"
              f"{s['Objects Recall'] * 100:>9.2f}{s['Boundary F-measure'] * 100:>9.2f}"
              f"{s['obj_detected_075_percentage'] * 100:>9.2f}")


if __name__ == "__main__":
    main()
