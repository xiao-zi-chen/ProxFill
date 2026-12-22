"""Fit the per-hole fill decision on measured segmentation utility.

`build_hole_utility.py` labels every connected invalid component with the change in the frozen
backbone's Object-F when that component's fill decision is flipped. This fits a small model to
predict that sign from GT-free descriptors, so at inference each hole is filled only when
filling it is expected to help.

Two things distinguish this from the earlier attempts. The unit is the hole rather than the
pixel, because a hole is what gets filled. And the target is the segmentation metric rather
than depth accuracy, which is where MADE went wrong: it reached 35% lower depth L1 and still
lost to a distance threshold, because reconstructing a hole well and knowing whether to
reconstruct it at all are different questions.

Samples are weighted by |delta|. Most components barely matter (only ~9% move Object-F by more
than 0.5 pp), and an unweighted fit spends its capacity on the ones that do not.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


def load(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    names = payload["protocol"]["feature_names"]
    records = payload["records"]
    X = np.array([[r["features"][n] for n in names] for r in records], dtype=np.float64)
    delta = np.array([r["fill_utility"] for r in records], dtype=np.float64)
    tau_default = np.array([r["tau_default_fills"] for r in records], dtype=bool)
    return payload, names, X, delta, tau_default


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--model", choices=["logreg", "gbm"], default="gbm")
    ap.add_argument("--min-weight", type=float, default=1e-4,
                    help="floor on |delta| so near-neutral holes still contribute a little")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    payload, names, X, delta, tau_default = load(args.labels)
    y = (delta > 0).astype(int)
    weight = np.maximum(np.abs(delta), args.min_weight)

    mu, sigma = X.mean(axis=0), X.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    Z = (X - mu) / sigma

    if args.model == "logreg":
        model = LogisticRegression(max_iter=4000, class_weight="balanced")
        model.fit(Z, y, sample_weight=weight)
        spec = {"kind": "logreg", "coef": model.coef_[0].tolist(),
                "intercept": float(model.intercept_[0])}
        importance = dict(zip(names, np.abs(model.coef_[0])))
    else:
        model = GradientBoostingClassifier(random_state=0, n_estimators=200, max_depth=3,
                                           learning_rate=0.05)
        model.fit(Z, y, sample_weight=weight)
        spec = {"kind": "gbm", "trees": None}       # serialised separately below
        importance = dict(zip(names, model.feature_importances_))

    predicted = model.predict(Z)
    # What the tau=8 rule achieves on the same labels, as the reference decision
    tau_correct = float(np.average((tau_default == (delta > 0)), weights=weight))
    model_correct = float(np.average((predicted == y), weights=weight))

    print(f"{len(y)} components, {y.mean():.1%} benefit from filling")
    print(f"weighted accuracy   tau=8 rule {tau_correct:.3f}   learned {model_correct:.3f}")
    print("top features: " + ", ".join(
        f"{n}={v:.3f}" for n, v in sorted(importance.items(), key=lambda kv: -kv[1])[:6]))

    bundle = {
        "features": names, "mean": mu.tolist(), "scale": sigma.tolist(),
        "model": spec,
        "fit": {"source": str(args.labels), "components": int(len(y)),
                "positive_rate": float(y.mean()),
                "weighted_accuracy": model_correct,
                "tau8_weighted_accuracy": tau_correct,
                "scene": payload["protocol"]["scene"],
                "severities": payload["protocol"]["severities"]},
        "importance": {k: float(v) for k, v in importance.items()},
    }
    if args.model == "gbm":
        import pickle
        import base64
        bundle["model"]["pickle_b64"] = base64.b64encode(pickle.dumps(model)).decode()
    args.out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f">>> wrote {args.out}")


if __name__ == "__main__":
    main()
