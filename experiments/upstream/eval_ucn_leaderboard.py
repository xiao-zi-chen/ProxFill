"""Clean-table numbers for UCN and UCN+ (crop refinement) with invalid-handling as a variable."""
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


from proxfill import proxfill as gated_fill


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["osd", "ocid"], required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--taus", type=float, nargs="+", default=[0, 8, 1e9],
                    help="0 = published zeros, 8 = the value selected on OCID ARID10, inf = fill")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    sys.path[:0] = [str(loc.UCN/"lib"), str(loc.UCN)]
    from fcn.config import cfg
    from locations import cfg_from_file
    from datasets.ocid_object import OCIDObject
    from datasets.osd_object import OSDObject
    from fcn.test_dataset import (clustering_features, crop_rois, filter_labels_depth,
                                  match_label_crop)
    from utils.evaluation import multilabel_metrics
    import networks

    weights = str(loc.WEIGHTS.parent)
    cfg_from_file(str(loc.CONFIG))
    cfg.MODE = "TEST"
    cfg.gpu_id = 0
    cfg.device = torch.device("cuda:0")
    is_osd = args.dataset == "osd"
    ds = (OSDObject("test", osd_object_path=args.dataset_root) if is_osd
          else OCIDObject("test", ocid_object_path=args.dataset_root))

    def load(name):
        ck = torch.load(f"{weights}/{name}", map_location="cpu")
        if isinstance(ck, dict) and "model" in ck:
            ck = ck["model"]
        return networks.seg_resnet34_8s_embedding(ds.num_classes, cfg.TRAIN.NUM_UNITS,
                                                  ck).cuda().eval()

    net = load("seg_resnet34_8s_embedding_cosine_rgbd_add_sampling_epoch_16.checkpoint.pth")
    net_crop = load("seg_resnet34_8s_embedding_cosine_rgbd_add_crop_sampling_epoch_16."
                    "checkpoint.pth")

    total = len(ds.image_files if is_osd else ds.image_paths)
    indices = list(range(min(args.limit or total, total)))

    # UCN samples mean-shift seeds from the torch RNG, so two variants evaluated in sequence
    # see different streams and the paired delta picks up ~0.15 pp of clustering noise. Reset
    # the stream before every variant: the comparison is then exactly paired.
    DETERMINISM_SEED = 20260917

    def run(sample, arr, use_filter):
        depth = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.float32)
        img = sample["image_color"].unsqueeze(0).cuda()
        lab = sample["label"].unsqueeze(0).cuda()
        db = depth.unsqueeze(0).cuda()
        torch.manual_seed(DETERMINISM_SEED)
        with torch.inference_mode():
            out, _ = clustering_features(net(img, lab, db).detach(), num_seeds=100)
            if use_filter:
                out = filter_labels_depth(out, db, 0.8 if is_osd else 0.5)
            refined = None
            rgb_c, out_c, rois, depth_c = crop_rois(img, out.clone(), db)
            if rgb_c.shape[0] > 0:
                labels_c, _ = clustering_features(net_crop(rgb_c, out_c, depth_c), num_seeds=100)
                refined, _ = match_label_crop(out, labels_c.cuda(), out_c, rois, depth_c)
        gt = lab.squeeze().cpu().numpy()

        def score(pred_t):
            pred = pred_t.squeeze().cpu().numpy()
            m = multilabel_metrics(pred, gt)
            return {k: float(v) for k, v in (m[0] if isinstance(m, tuple) else m).items()}

        return score(out), score(refined if refined is not None else out)

    rows = []
    for i in indices:
        sample = ds[i]
        raw = sample["depth"].numpy()
        started = time.perf_counter()
        entry = {"index": i, "native_invalid": float((raw[2] <= 0).mean())}
        for tau in args.taus:
            handling = ("zeros" if tau == 0 else
                        ("fill" if tau > 1e8 else f"gate{tau:g}"))
            arr = gated_fill(raw.copy(), tau)
            for use_filter in (True, False):
                base, crop = run(sample, arr, use_filter)
                flag = "on" if use_filter else "off"
                entry[f"UCN|{handling}|filter={flag}"] = base
                entry[f"UCN+|{handling}|filter={flag}"] = crop
        entry["elapsed_sec"] = time.perf_counter() - started
        rows.append(entry)
        if len(rows) % 100 == 0:
            print(f"  {len(rows)}/{len(indices)}", flush=True)

    keys = [k for k in rows[0] if "|" in k]
    summary = {k: {m: float(np.mean([r[k][m] for r in rows])) for m in rows[0][keys[0]]}
               for k in keys}
    Path(args.output).write_text(json.dumps({
        "protocol": {"method": "UCN / UCN+ official checkpoints", "dataset": args.dataset,
                     "images": len(rows),
                     "invalid_handling": ["published input", "gated fill", "unconditional fill"],
                     "note": "training-free; official weights unchanged"},
        "summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    print(f"\n{args.dataset.upper()} clean ({len(rows)} images, native invalid "
          f"{np.mean([r['native_invalid'] for r in rows]):.1%})")
    print(f"{'variant':<26}{'Obj-F':>9}{'Obj-P':>9}{'Obj-R':>9}{'Bnd-F':>9}{'F@75':>9}")
    for k in keys:
        s = summary[k]
        print(f"{k:<26}{s['Objects F-measure'] * 100:>9.2f}{s['Objects Precision'] * 100:>9.2f}"
              f"{s['Objects Recall'] * 100:>9.2f}{s['Boundary F-measure'] * 100:>9.2f}"
              f"{s['obj_detected_075_percentage'] * 100:>9.2f}")


if __name__ == "__main__":
    main()
