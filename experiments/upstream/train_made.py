"""Train MADE: confidence-gated depth completion in front of a frozen RGB-D UOIS backbone."""
from __future__ import annotations
import locations as loc

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


from proxfill.corruption import apply_sensor_missing, build_shape_bank
from frontend import MADE, count_parameters, frontend_inputs


def scene_of(path):
    text = str(path)                       # OCIDObject stores Path objects, not strings
    return "ARID10" if "ARID10" in text else ("ARID20" if "ARID20" in text else "YCB10")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", default="data/OCID-dataset")
    ap.add_argument("--train-scene", default="ARID10", help="scene group used for fitting")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--severity-range", type=float, nargs=2, default=[0.03, 0.25])
    ap.add_argument("--seed", type=int, default=20260916)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path[:0] = [str(loc.UCN/"lib"), str(loc.UCN)]
    from fcn.config import cfg
    from locations import cfg_from_file
    from datasets.ocid_object import OCIDObject

    cfg_from_file(str(loc.CONFIG))
    cfg.MODE = "TEST"
    cfg.gpu_id = 0
    cfg.device = torch.device("cuda:0")
    ds = OCIDObject("test", ocid_object_path=args.dataset_root)

    train_idx = [i for i, p in enumerate(ds.image_paths) if scene_of(p) == args.train_scene]
    if not train_idx:
        raise SystemExit(f"no frames for scene group {args.train_scene}")
    print(f"fitting on {args.train_scene}: {len(train_idx)} frames "
          f"(held out: {sorted({scene_of(p) for p in ds.image_paths}) })", flush=True)

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    # Cache a working subset in RAM; the shape bank comes from the SAME split, never from the
    # held-out scenes, so no test-set statistic leaks into the corruption used for fitting.
    cache_idx = train_idx if len(train_idx) <= 400 else \
        [train_idx[i] for i in np.linspace(0, len(train_idx) - 1, 400, dtype=int)]
    clouds = [ds[i]["depth"].numpy() for i in cache_idx]
    colours = [ds[i]["image_color"].numpy() for i in cache_idx]
    bank = build_shape_bank([c[2] for c in clouds])
    print(f"cached {len(clouds)} frames, shape bank = {len(bank[0])} components", flush=True)

    model = MADE().cuda()
    print(f"MADE trainable parameters: {count_parameters(model):,}", flush=True)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.iters)

    def make_example(pos, severity):
        """Remove real returns, then ask the model to predict exactly those values."""
        clean = clouds[pos]                       # native holes only; these stay invalid
        native_invalid = clean[2] <= 0
        corrupted = apply_sensor_missing(clean[2].copy(), bank, severity,
                                         np.random.default_rng(int(rng.integers(1 << 30))),
                                         exclude_source=pos)
        added = (corrupted <= 0) & (~native_invalid)
        if added.sum() < 64:
            return None
        degraded = clean.copy()
        degraded[:, added] = 0
        stack, filled, validity, scale = frontend_inputs(degraded, colours[pos])
        return (stack, filled, validity, scale, clean, added)

    history = []
    started = time.perf_counter()
    for step in range(1, args.iters + 1):
        batch = []
        while len(batch) < args.batch:
            severity = float(rng.uniform(*args.severity_range))
            example = make_example(int(rng.integers(len(clouds))), severity)
            if example is not None:
                batch.append(example)

        stacks = torch.from_numpy(np.stack([b[0] for b in batch])).cuda()
        filled = torch.from_numpy(np.stack([b[1] for b in batch])).cuda()
        validity = torch.from_numpy(np.stack([b[2] for b in batch])[:, None]).cuda()
        scales = torch.tensor([b[3] for b in batch]).view(-1, 1, 1, 1).cuda()
        target = torch.from_numpy(np.stack([b[4] for b in batch])).cuda()
        supervised = torch.from_numpy(np.stack([b[5] for b in batch])[:, None]).cuda()

        predicted, confidence = model(stacks, filled, validity, scales)
        # depth-space L1 on the removed real returns only, normalised by scene scale
        error = (predicted - target).abs().mean(dim=1, keepdim=True) / scales
        weight = supervised.float()
        denominator = weight.sum().clamp(min=1.0)
        loss_depth = (error * weight).sum() / denominator
        # the head predicts its own reliability: 1 where the fill is accurate, 0 where it is not
        with torch.no_grad():
            accuracy = (1.0 - (error / 0.05).clamp(max=1.0)).detach()
        loss_conf = (F.binary_cross_entropy(confidence, accuracy, reduction="none")
                     * weight).sum() / denominator
        loss = loss_depth + 0.1 * loss_conf

        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()

        if step % 50 == 0 or step == 1:
            # nearest-fill is the zero-parameter reference: same masked L1, residual = 0
            with torch.no_grad():
                baseline = ((filled - target).abs().mean(dim=1, keepdim=True) / scales
                            * weight).sum() / denominator
            record = {"step": step, "loss": float(loss), "depth_l1": float(loss_depth),
                      "nearest_fill_l1": float(baseline), "conf_bce": float(loss_conf),
                      "lr": schedule.get_last_lr()[0]}
            history.append(record)
            print(f"  step {step:5d}  L1 {record['depth_l1']:.5f}  "
                  f"(nearest-fill {record['nearest_fill_l1']:.5f})  "
                  f"conf {record['conf_bce']:.4f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(),
                "config": vars(args),
                "parameters": count_parameters(model),
                "history": history,
                "split": {"fitted_on": args.train_scene, "frames": len(cache_idx),
                          "held_out": "OCID ARID20 + YCB10, and all of OSD-111"}}, out)
    print(f"\ntrained {args.iters} steps in {(time.perf_counter() - started) / 60:.1f} min")
    print(f">>> wrote {out}")
    print(json.dumps(history[-1], indent=2))


if __name__ == "__main__":
    main()
