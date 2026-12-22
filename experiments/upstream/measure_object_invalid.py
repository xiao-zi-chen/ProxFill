"""Per-frame fraction of GT-object pixels with no depth return."""
from __future__ import annotations
import locations as loc

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["osd", "ocid"], required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--indices", type=Path,
                    help="JSON list of dataset indices; default = all frames")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    sys.path[:0] = [str(loc.UCN/"lib"), str(loc.UCN)]
    from fcn.config import cfg
    from locations import cfg_from_file
    from datasets.ocid_object import OCIDObject
    from datasets.osd_object import OSDObject

    cfg_from_file(str(loc.CONFIG))
    cfg.MODE = "TEST"
    cfg.gpu_id = 0
    cfg.device = torch.device("cuda:0")
    is_osd = args.dataset == "osd"
    ds = (OSDObject("test", osd_object_path=args.dataset_root) if is_osd
          else OCIDObject("test", ocid_object_path=args.dataset_root))

    total = len(ds.image_files if is_osd else ds.image_paths)
    indices = (json.loads(args.indices.read_text()) if args.indices else list(range(total)))

    table = {}
    for i in indices:
        sample = ds[i]
        invalid = sample["depth"].numpy()[2] <= 0
        label = sample["label"].numpy().squeeze()
        objects = label > 0
        table[str(i)] = float(invalid[objects].mean()) if objects.any() else 0.0
        if len(table) % 200 == 0:
            print(f"  {len(table)}/{len(indices)}", flush=True)

    values = np.array(list(table.values()))
    Path(args.output).write_text(json.dumps({args.dataset: table}, indent=2), encoding="utf-8")
    print(f"{args.dataset}: {len(table)} frames, object-region invalid fraction "
          f"mean {values.mean():.3f}  p5/p50/p95 "
          f"{np.percentile(values, 5):.3f}/{np.percentile(values, 50):.3f}/"
          f"{np.percentile(values, 95):.3f}")
    print(f">>> wrote {args.output}")


if __name__ == "__main__":
    main()
