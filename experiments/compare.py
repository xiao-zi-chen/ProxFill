"""Compare a full UCN extended-budget rerun with archived paired scores."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("Objects F-measure", "Boundary F-measure")


def compare(file, allow_subset=False):
    run = json.loads(file.read_text(encoding="utf-8"))
    p = run["protocol"]
    if not ((allow_subset or (run["complete"] and p["full_split"])) and p["source"] == "arid10"
            and p["tries_per_shape"] == 120 and .2 in p["severity"] and not p["masks_only"]):
        raise ValueError("Use a complete ARID10 extended-budget UCN run with severity 0.2")
    name = {"osd": "osd", "ocid200": "ocid"}[p["dataset"]]
    rec = ROOT / f"evidence/controls/matched20_{name}.json"
    archived = json.loads(rec.read_text(encoding="utf-8"))
    if p["hardware"]["checkpoint_sha256"] != archived["protocol"]["model"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint mismatch")
    errors, diff = [], []
    all_frames = {r["frame"]: r for r in archived["rows"]}
    names = [r["frame"] for r in run["rows"]]
    if not names or len(set(names)) != len(names) or names != p["targets"][:len(names)]:
        raise ValueError("Missing or repeated frames")
    if not allow_subset and names != list(all_frames):
        raise ValueError("Expected the entire target split")
    for r in run["rows"]:
        a = all_frames[r["frame"]]
        if (r["frame"] != a["frame"] or r["index"] != a["index"] or
                r["removal"]["sev0.2"]["sha256"] != a["extended_mask_sha256"]):
            raise ValueError("Unpaired frame or altered mask")
        entry = {}
        for flag in ("on", "off"):
            for m, key in (("zeros", "zero"), ("proxfill", "proxfill")):
                scores = r["metrics"][f"sev0.2|{m}|filter={flag}"]
                entry[m] = np.array([scores[k] - a[key][flag][k] for k in METRICS])
                errors.extend(entry[m].tolist())
            if flag == "on":
                diff.append(entry["proxfill"] - entry["zeros"])
    return {"dataset": p["dataset"], "device": p["hardware"]["device"], "frames": len(run["rows"]),
            "full_split": names == list(all_frames), "mask_hashes_verified": len(run["rows"]),
            "paired_scores": len(errors), "exact_matches": errors.count(0.0),
            "max_abs_error_per_frame_pp": 100 * float(np.max(np.abs(errors))),
            "filter_on_gain_difference_pp": dict(zip(METRICS, (100 * np.mean(diff, axis=0)).tolist()))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--exact", action="store_true", help="Also require exact scores for this environment")
    parser.add_argument("--allow-subset", action="store_true", help="Check only the saved portion of each run")
    args = parser.parse_args()
    results = [compare(file, args.allow_subset) for file in args.runs]
    print(json.dumps(results, indent=2, allow_nan=False))
    if args.exact and any(r["exact_matches"] != r["paired_scores"] for r in results):
        raise SystemExit("Exact equality failed. Inspect the hardware and inference-seed differences.")
