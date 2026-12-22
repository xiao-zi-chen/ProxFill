"""Qualitative panels: what the invalid-as-origin flaw actually does to a segmentation."""
from __future__ import annotations
import locations as loc

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


from proxfill.corruption import apply_sensor_missing, build_shape_bank

PANEL_W = 260          # per-cell width in the output mosaic
LABELS = ["RGB", "no depth return", "ground truth", "published", "ours"]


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


def mask_colour(index):
    """Deterministic, reasonably distinct BGR per instance id."""
    hsv = np.uint8([[[(index * 53) % 180, 190, 245]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def overlay(rgb_bgr, labels):
    vis = rgb_bgr.copy()
    for i in np.unique(labels):
        if i == 0:
            continue
        m = labels == i
        colour = mask_colour(int(i))
        vis[m] = (0.45 * vis[m] + 0.55 * np.array(colour)).astype(np.uint8)
        contours, _ = cv2.findContours((m * 255).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, colour, 2)
    return vis


def invalid_panel(rgb_bgr, invalid):
    """RGB dimmed, with the no-return region painted in the figure's accent orange."""
    vis = (rgb_bgr * 0.45).astype(np.uint8)
    vis[invalid] = (52, 104, 235)                      # BGR of #eb6834
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["osd", "ocid"], default="osd")
    ap.add_argument("--dataset-root",
                    default="data/osd")
    ap.add_argument("--severity", type=float, default=0.10)
    ap.add_argument("--tau", type=float, default=8.0)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--scan", type=int, default=60, help="frames to search over")
    ap.add_argument("--out", required=True)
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
    threshold = 0.8 if is_osd else 0.5
    SEED = 20260917

    scan = min(args.scan, len(ds.image_files if is_osd else ds.image_paths))
    samples = [ds[i] for i in range(scan)]
    clouds = [s["depth"].numpy() for s in samples]
    bank = build_shape_bank([c[2] for c in clouds])

    def segment(sample, arr):
        depth = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.float32)
        img = sample["image_color"].unsqueeze(0).cuda()
        lab = sample["label"].unsqueeze(0).cuda()
        db = depth.unsqueeze(0).cuda()
        torch.manual_seed(SEED)
        with torch.inference_mode():
            out, _ = clustering_features(net(img, lab, db).detach(), num_seeds=100)
            out = filter_labels_depth(out, db, threshold)
        pred = out.squeeze().cpu().numpy()
        gt = lab.squeeze().cpu().numpy()
        m = multilabel_metrics(pred, gt)
        m = m[0] if isinstance(m, tuple) else m
        return pred, gt, float(m["Objects F-measure"])

    picks = []
    for i, (sample, raw) in enumerate(zip(samples, clouds)):
        rng = np.random.default_rng(20260831 + i)
        corrupted = apply_sensor_missing(raw[2].copy(), bank, args.severity, rng,
                                         exclude_source=i)
        degraded = raw.copy()
        degraded[:, (corrupted <= 0) & (raw[2] > 0)] = 0
        pub, gt, f_pub = segment(sample, degraded)
        ours, _, f_ours = segment(sample, gated_fill(degraded, args.tau))
        picks.append({"index": i, "gain": f_ours - f_pub, "f_pub": f_pub, "f_ours": f_ours,
                      "degraded": degraded, "pub": pub, "ours": ours, "gt": gt})
        if (i + 1) % 20 == 0:
            print(f"  scanned {i + 1}/{scan}", flush=True)

    picks.sort(key=lambda p: -p["gain"])
    chosen = picks[:args.rows]

    rows = []
    for p in chosen:
        sample = samples[p["index"]]
        bgr = (sample["image_color_bgr"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        invalid = p["degraded"][2] <= 0
        cells = [bgr, invalid_panel(bgr, invalid), overlay(bgr, p["gt"]),
                 overlay(bgr, p["pub"]), overlay(bgr, p["ours"])]
        h = int(PANEL_W * bgr.shape[0] / bgr.shape[1])
        cells = [cv2.resize(c, (PANEL_W, h)) for c in cells]
        # thin white separator, no borders drawn on the images themselves
        sep = np.full((h, 3, 3), 255, np.uint8)
        row = cells[0]
        for c in cells[1:]:
            row = np.hstack([row, sep, c])
        rows.append(row)

    gap = np.full((3, rows[0].shape[1], 3), 255, np.uint8)
    body = rows[0]
    for r in rows[1:]:
        body = np.vstack([body, gap, r])

    header = np.full((22, body.shape[1], 3), 255, np.uint8)
    step = PANEL_W + 3
    for j, name in enumerate(LABELS):
        (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_DUPLEX, 0.48, 1)
        cv2.putText(header, name, (j * step + (PANEL_W - tw) // 2, 15),
                    cv2.FONT_HERSHEY_DUPLEX, 0.48, (40, 40, 40), 1, cv2.LINE_AA)
    mosaic = np.vstack([header, body])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, mosaic, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    meta = [{"index": p["index"], "f_published": round(p["f_pub"] * 100, 2),
             "f_ours": round(p["f_ours"] * 100, 2), "gain": round(p["gain"] * 100, 2)}
            for p in chosen]
    Path(args.out).with_suffix(".json").write_text(json.dumps(
        {"dataset": args.dataset, "severity": args.severity, "tau": args.tau,
         "columns": LABELS, "rows": meta}, indent=2), encoding="utf-8")
    print(f"\n{args.out}  ({mosaic.shape[1]}x{mosaic.shape[0]})")
    for m in meta:
        print(f"  frame {m['index']:>3}: published {m['f_published']:>6.2f} -> "
              f"ours {m['f_ours']:>6.2f}   (+{m['gain']:.2f})")


if __name__ == "__main__":
    main()
