"""Full-frame HouseCat6D test transfer with official UCN weights and fixed tau=8."""
from __future__ import annotations
import locations as loc

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path[:0] = [str(loc.UCN/"lib"), str(loc.UCN)]
from proxfill import proxfill as gated_fill
from fcn.config import cfg
from locations import cfg_from_file
from fcn.test_dataset import clustering_features, filter_labels_depth
from utils.evaluation import multilabel_metrics
import networks

METRICS = ("Objects Precision", "Objects Recall", "Objects F-measure",
           "Boundary Precision", "Boundary Recall", "Boundary F-measure",
           "obj_detected_075_percentage")


def load_frame(root, scene, frame, resolution):
    folder = root / scene
    rgb = cv2.imread(str(folder / "rgb" / (frame + ".png")))
    depth = cv2.imread(str(folder / "depth" / (frame + ".png")), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(folder / "instance" / (frame + ".png")), cv2.IMREAD_UNCHANGED)
    if rgb is None or depth is None or mask is None:
        raise FileNotFoundError(f"Incomplete {scene}/{frame}")
    if depth.ndim == 3:
        depth = depth[:, :, 1].astype(np.uint16) * 256 + depth[:, :, 2].astype(np.uint16)
        depth[depth == 32001] = 0
    if depth.dtype != np.uint16:
        raise ValueError("Expected millimeter uint16 depth")
    if mask.ndim == 3:
        mask = mask[:, :, 2]
    ids = {int(line.split()[0]) for line in (folder / "meta.txt").read_text().splitlines() if line.strip()}
    assert set(np.unique(mask)) <= ids | {0, 255}
    mask = mask.copy()
    mask[mask == 255] = 0
    K = np.loadtxt(folder / "intrinsics.txt").reshape(3, 3)
    source_shape = list(depth.shape)
    assert rgb.shape[:2] == depth.shape == mask.shape
    if resolution == "vga":
        sx, sy = 640 / depth.shape[1], 480 / depth.shape[0]
        rgb = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)
        depth = cv2.resize(depth, (640, 480), interpolation=cv2.INTER_NEAREST_EXACT)
        mask = cv2.resize(mask, (640, 480), interpolation=cv2.INTER_NEAREST_EXACT)
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
        K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    z = depth.astype(np.float32) / 1000
    vv, uu = np.indices(z.shape, dtype=np.float32)
    xyz = np.stack([(uu-K[0, 2])*z/K[0, 0], (vv-K[1, 2])*z/K[1, 1], z]).astype(np.float32)
    info = {"source_shape": source_shape, "evaluation_shape": list(z.shape),
            "native_invalid_fraction": float((z == 0).mean()),
            "object_invalid_fraction": float((z[mask > 0] == 0).mean()),
            "objects_present": int(len(np.unique(mask[mask > 0])))}
    return rgb, xyz, mask, info


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/housecat6d_test")
    ap.add_argument("--selection", required=True)
    ap.add_argument("--resolution", choices=["vga", "native"], default="vga")
    ap.add_argument("--seed", type=int, default=20260917)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    root = Path(args.root)
    selection = json.loads(Path(args.selection).read_text())
    frames = [(scene, frame) for scene, ids in selection["frame_ids"].items() for frame in ids]
    config = str(loc.CONFIG)
    ckpt = str(loc.WEIGHTS)
    cfg_from_file(config)
    cfg.MODE = "TEST"
    cfg.gpu_id = 0
    cfg.device = torch.device("cuda:0")
    weights = torch.load(ckpt, map_location="cpu")
    if isinstance(weights, dict) and "model" in weights:
        weights = weights["model"]
    net = networks.seg_resnet34_8s_embedding(2, cfg.TRAIN.NUM_UNITS, weights).cuda().eval()
    mean = torch.tensor(cfg.PIXEL_MEANS / 255).float()
    protocol = dict(vars(args), frames=len(frames), taus=[0, 8, 1e9],
                    checkpoint_sha256=digest(ckpt), script_sha256=digest(__file__),
                    selection_sha256=digest(args.selection),
                    filter_threshold=0.8, filter_origin="OSD setting inherited before HouseCat inference; also report filter off",
                    depth="Official real depth in millimeters / 1000; GT depth not read",
                    ground_truth="Official instance map; 255 background mapped to 0; IDs verified against meta.txt",
                    resizing="VGA: area RGB, nearest-exact depth/mask, pixel-center scaled intrinsics; native: unchanged",
                    model_inputs="Full RGB and backprojected real depth only. No GT cropping or annotation input.",
                    reuse_identical_filter_metrics=True,
                    selection_note="No hyperparameter tuning on HouseCat6D. Pilot100 fixed uniformly across 5 scenes. Full=2929 test frames.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    rows = []
    started = time.monotonic()

    def aggregate(group):
        return {k: {m: float(np.mean([r[k][m] for r in group])) for m in METRICS}
                for k in group[0] if "|" in k} if group else {}

    def save(complete=False):
        per_scene = {scene: aggregate([r for r in rows if r["scene"] == scene])
                     for scene in sorted({r["scene"] for r in rows})}
        doc = {"complete": complete, "protocol": protocol, "rows": rows,
               "summary": aggregate(rows), "per_scene": per_scene,
               "elapsed_seconds": time.monotonic()-started}
        target = output if complete else output.with_suffix(".partial.json")
        temp = target.with_suffix(target.suffix+".tmp")
        temp.write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(target)

    print(f"START HouseCat6D {len(frames)} frames at {args.resolution}", flush=True)
    for scene, frame in frames:
        bgr, xyz, gt, info = load_frame(root, scene, frame, args.resolution)
        image = (torch.from_numpy(bgr.copy()).float()/255-mean).permute(2, 0, 1).unsqueeze(0).cuda()
        row = dict(scene=scene, frame=frame, **info)
        for tau in (0, 8, 1e9):
            db = torch.from_numpy(gated_fill(xyz, tau)).unsqueeze(0).cuda()
            torch.manual_seed(args.seed)
            with torch.inference_mode():
                out, _ = clustering_features(net(image, None, db).detach(), num_seeds=100)
                filtered = filter_labels_depth(out.clone(), db, 0.8)
            raw_pred = out.squeeze().cpu().numpy()
            filtered_pred = filtered.squeeze().cpu().numpy()
            for flag, pred in [("off", raw_pred), ("on", filtered_pred)]:
                if flag == "on" and np.array_equal(raw_pred, filtered_pred):
                    row[f"tau{tau:g}|filter=on"] = dict(row[f"tau{tau:g}|filter=off"])
                    continue
                metrics = multilabel_metrics(pred, gt)
                metrics = metrics[0] if isinstance(metrics, tuple) else metrics
                row[f"tau{tau:g}|filter={flag}"] = {k: float(metrics[k]) for k in METRICS}
        rows.append(row)
        if len(rows) % 10 == 0 or len(rows) == len(frames):
            save()
            elapsed = time.monotonic()-started
            print(f"PROGRESS {len(rows)}/{len(frames)} elapsed={elapsed:.1f}s eta={elapsed/len(rows)*(len(frames)-len(rows)):.1f}s", flush=True)
    save(True)
    print(f"COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
