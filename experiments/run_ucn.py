"""Run paired UCN comparisons on OSD and OCID, or replay corruption masks without torch."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from classical import make_variants, METRICS, VARIANTS
from inputs import ROOT, prepare, load
from proxfill.corruption import apply_sensor_missing


def digest(mask):
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def corrupt(raw, bank, index, exclude, severity, tries):
    depth = apply_sensor_missing(raw[2], bank, severity, np.random.default_rng(20260831 + index),
                                 exclude_source=exclude, tries_per_shape=tries)
    removed = (raw[2] > 0) & (depth <= 0)
    xyz = raw.copy()
    xyz[:, removed] = 0  # Native Z=0 can have finite X/Y on OCID.
    return xyz, removed


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["osd", "ocid200", "ocid1570"], default="osd")
    p.add_argument("--source", choices=["same", "osd-learn", "arid10"], default="same")
    p.add_argument("--severity", type=float, nargs="+", default=[0., .2])
    p.add_argument("--tries", type=int, choices=[12, 120], default=12)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["zeros", "proxfill"])
    p.add_argument("--seed", type=int, default=20260917)
    p.add_argument("--start", type=int, default=0, help="Zero-based offset in the target list")
    p.add_argument("--limit", type=int)
    p.add_argument("--masks-only", action="store_true", help="Do not load UCN or run neural inference")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error("limit must be positive")
    if a.dataset != "osd" and set(a.variants) - {"zeros", "proxfill", "nearest_all"}:
        p.error("The classical baselines are defined for OSD only")
    if len(set(a.severity)) != len(a.severity) or not all(0 <= s <= 1 for s in a.severity):
        p.error("Specify distinct severities in [0, 1]")
    return a


def main():
    a = arguments()
    partial = a.out.with_suffix(".partial.json")
    if a.out.exists() or partial.exists() != a.resume:
        raise FileExistsError("Choose a fresh output, or use --resume with a matching partial file")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    bank, lookup, targets = prepare(a.dataset, a.source)
    if not 0 <= a.start < len(targets):
        raise ValueError("Start must index a target frame")
    limit = targets[a.start:][:a.limit]
    threshold = .8 if a.dataset == "osd" else .5
    protocol = {"dataset": a.dataset, "source": a.source, "targets": [x["path"] for x in limit],
                "source_frames": list(lookup), "shapes": len(bank[0]), "seed": a.seed,
                "prior_sha256": hashlib.sha256(bank[1].tobytes()).hexdigest(),
                "severity": a.severity, "tries_per_shape": a.tries, "variants": a.variants,
                "tau": 8, "threshold": threshold, "corruption_seed_base": 20260831,
                "masks_only": a.masks_only, "full_split": len(limit) == len(targets),
                "code": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                         for directory in (ROOT / "experiments", ROOT / "src/proxfill")
                         for f in sorted(directory.glob("*.py"))
                         if f.name not in {"compare.py", "cleargrasp.py"}}}
    if not a.masks_only:
        from ucn_runtime import FrozenUCN
        from exact_metrics import multilabel_metrics
        model = FrozenUCN(a.seed)
        protocol["hardware"] = model.protocol
    reference = {}
    if a.source == "arid10" and a.dataset in ("osd", "ocid200") and .2 in a.severity:
        dataset = "osd" if a.dataset == "osd" else "ocid"
        ref = ROOT / f"evidence/controls/matched20_{dataset}.json"
        data = json.loads(ref.read_text(encoding="utf-8"))
        if protocol["prior_sha256"] != data["protocol"]["prior_sha256"]:
            raise ValueError("Placement prior differs from the reference experiment")
        reference = {r["frame"]: r for r in data["rows"]}
    rows = []
    if a.resume:
        old = json.loads(partial.read_text(encoding="utf-8"))
        rows = old["rows"]
        if old["protocol"] != protocol or [r["frame"] for r in rows] != protocol["targets"][:len(rows)]:
            raise ValueError("Partial run has incompatible settings or frame order")
    started = time.monotonic()
    for i, item in enumerate(limit[len(rows):], len(rows) + 1):
        bgr, raw, gt = load(item)
        name = item["path"]
        row = {"frame": name, "index": item["index"], "removal": {}, "metrics": {}}
        for s in a.severity:
            xyz, removed = corrupt(raw, bank, item["index"], lookup.get(name), s, a.tries)
            key = f"sev{s:g}"
            count = int(removed.sum())
            valid = int((raw[2] > 0).sum())
            row["removal"][key] = {"removed": count, "valid": valid, "fraction": count / valid,
                                   "sha256": digest(removed)}
            if s == .2 and reference:
                expected = reference[name]
                if valid != expected["valid"] or count != expected["removed" if a.tries == 120 else "old_removed"]:
                    raise ValueError(f"Removal count mismatch at {name}")
                if a.tries == 120 and digest(removed) != expected["extended_mask_sha256"]:
                    raise ValueError(f"Mask digest mismatch at {name}")
            if a.masks_only:
                continue
            variants, _ = make_variants(bgr, xyz, a.variants)
            for variant, cloud in variants.items():
                for flag, pred in model.infer(bgr, cloud, threshold=threshold).items():
                    scores = multilabel_metrics(pred, gt)
                    row["metrics"][f"{key}|{variant}|filter={flag}"] = {k: float(scores[k]) for k in METRICS}
        rows.append(row)
        if i == 1 or i % 10 == 0 or i == len(limit):
            temp = partial.with_suffix(".tmp")
            temp.write_text(json.dumps({"complete": False, "protocol": protocol, "rows": rows},
                                       allow_nan=False), encoding="utf-8")
            temp.replace(partial)
            print(f"{i}/{len(limit)} frames | {time.monotonic() - started:.1f} s", flush=True)
    means = {k: {m: 100 * float(np.mean([r["metrics"][k][m] for r in rows])) for m in METRICS}
             for k in rows[0]["metrics"]}
    achieved = {k: 100 * float(np.mean([r["removal"][k]["fraction"] for r in rows]))
                for k in rows[0]["removal"]}
    result = {"complete": True, "protocol": protocol, "rows": rows, "achieved_pct": achieved,
              "scores_pct": means}
    final = partial.with_suffix(".tmp")
    final.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    final.replace(a.out)
    partial.unlink(missing_ok=True)
    print("Achieved removal (%)", achieved)
    for key, scores in means.items():
        print(f"{key:42s}  Object-F {scores['Objects F-measure']:6.2f}  Boundary-F {scores['Boundary F-measure']:6.2f}")


if __name__ == "__main__":
    main()
