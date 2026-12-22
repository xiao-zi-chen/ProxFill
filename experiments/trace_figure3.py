"""Read a native OSD input, trace frozen UCN features, and export numeric diagnostics.
Run with the inference setup in docs/inference.md. Only numerical summaries go in the figure kit.
"""

from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "repo", type=Path, help="Path to a ProxFill repository with the UCN dependencies configured"
)
parser.add_argument("output", type=Path, help="Directory for new trace files")
args = parser.parse_args()
repo = args.repo.resolve()
out = args.output.resolve()
out.mkdir(exist_ok=True, parents=True)
sys.path[:0] = [str(repo / "src"), str(repo / "experiments")]
from inputs import load, SPLITS
from proxfill import proxfill
from ucn_runtime import FrozenUCN
from exact_metrics import multilabel_metrics

item = SPLITS["osd"][14]
assert item["path"] == "learn21"
bgr, x, gt = load(item)
native = x[2] > 0
local = proxfill(x, 8)
mask = (local[2] > 0) & ~native
shuffle = local.copy()
permutation_seed = 20260926 + item["index"]
rng = np.random.default_rng(permutation_seed)
perm = rng.permutation(int(mask.sum()))
shuffle[:, mask] = local[:, mask][:, perm]
np.testing.assert_array_equal(shuffle[:, mask][:, np.argsort(perm)], local[:, mask])
np.testing.assert_array_equal(shuffle[:, ~mask], x[:, ~mask])
np.testing.assert_array_equal(local[:, ~mask], x[:, ~mask])
np.testing.assert_array_equal(shuffle[2] > 0, local[2] > 0)
np.testing.assert_array_equal(local[:, 176, 215], x[:, 179, 210])
np.testing.assert_array_equal(local[:, 176, 218], np.zeros(3))
net = FrozenUCN(20260917, device="cpu")
assert net.net.normalize and net.net.fusion_type == "add"
cache = {}


def track(key):
    def fn(m, inp, y):
        cache[key] = y[0].detach().cpu().numpy()

    return fn


net.net.fcn.register_forward_hook(track("rgb"))
net.net.fcn_depth.register_forward_hook(track("xyz"))
net.net.register_forward_hook(track("feat"))
report = {
    "input": item,
    "hardware": net.protocol,
    "native_valid": int(native.sum()),
    "native_holes": int((~native).sum()),
    "copied": int(mask.sum()),
    "permutation_seed": permutation_seed,
    "filter": 0.8,
    "variants": {},
}
print(
    "ground truth",
    np.unique(gt, return_counts=True),
    report["native_holes"],
    report["copied"],
    flush=True,
)
np.savez_compressed(out / "frame.npz", mask=mask, gt=gt, xyz=x)
rgbhash = None
for label, xyz in [("zeros", x), ("proxfill", local), ("shuffled", shuffle)]:
    pred = net.infer(bgr, xyz, 0.8)
    raw, final = pred["off"], pred["on"]
    F = cache["feat"]
    g = cache["rgb"] + cache["xyz"]
    np.testing.assert_allclose(
        F, g / np.linalg.norm(g, axis=0, keepdims=True), atol=2e-6, rtol=1e-5
    )
    hashval = hashlib.sha256(cache["rgb"].tobytes()).hexdigest()
    if rgbhash is None:
        rgbhash = hashval
    assert rgbhash == hashval
    del g
    # Two fixed probe pixels for display only. No coordinates enter inference.
    anchors = [(310, 195), (310, 300)]
    z = [F[:, v, u] for u, v in anchors]
    sim = np.einsum("c,cyx->yx", z[0], F)
    d = {
        "cosine": float(z[0] @ z[1]),
        "feature_shape": list(F.shape),
        "rgb_digest": hashval,
        "raw_support": [],
        "anchor_uv": anchors,
        "gt_at_anchors": [int(gt[v, u]) for u, v in anchors],
        "masks_at_anchors": [int(final[v, u]) for u, v in anchors],
    }
    for ident in np.unique(raw):
        if ident == 0:
            continue
        sel = raw == ident
        yy, xx = np.where(sel)
        d["raw_support"].append(
            dict(
                ident=int(ident),
                size=int(sel.sum()),
                count=int((xyz[2][sel] > 0).sum()),
                fraction=float((xyz[2][sel] > 0).mean()),
                kept=bool(np.any(final == ident)),
                box=list(map(int, [xx.min(), yy.min(), xx.max(), yy.max()])),
            )
        )
    for name, img in pred.items():
        m = multilabel_metrics(img, gt)
        d[name] = {k: 100 * float(m[k]) for k in ["Objects F-measure", "Boundary F-measure"]}
    np.savez_compressed(
        out / (label + ".npz"),
        sim=sim,
        raw=raw,
        final=final,
        z=xyz[2],
        selected=F[:, 176, 198:239],
        probes=np.stack(z),
        pf=F[:, ::5, ::5],
        rf=cache["rgb"][:, ::5, ::5],
        df=cache["xyz"][:, ::5, ::5],
    )
    report["variants"][label] = d
    print(
        label,
        d["feature_shape"],
        round(d["cosine"], 4),
        d["on"],
        d["masks_at_anchors"],
        len(d["raw_support"]),
        [(k["size"], round(k["fraction"], 3)) for k in d["raw_support"] if k["size"] > 300],
        flush=True,
    )
    (out / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")
    cache.clear()
