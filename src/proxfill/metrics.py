"""Overlap metrics and GT-assisted subset diagnostics.

Assignment maximizes total pairwise F and the readout sums intersections.
The SciPy implementation can break equal-cost assignment ties differently
from upstream Munkres. Use the upstream evaluator for paper inference.
Boundary scores require the boundary maps or their evaluated scores.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

OBJECT_KEYS = ("Objects Precision", "Objects Recall", "Objects F-measure",
               "obj_detected_075_percentage")


def f_matrix(inter, gt_areas, pred_areas):
    """Pairwise Overlap F between every GT and every predicted instance."""
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(pred_areas[None, :] > 0, inter / pred_areas[None, :], 0.0)
        rec = np.where(gt_areas[:, None] > 0, inter / gt_areas[:, None], 0.0)
        denom = prec + rec
        f = np.where(denom > 0, 2 * prec * rec / denom, 0.0)
    return np.nan_to_num(f)


def score_subset(inter, gt_areas, pred_areas, subset, obj_detect_threshold=0.75):
    """Overlap P/R/F and F@75 for selected prediction indices.

    `inter` is [n_gt, n_pred] pixel intersections; `subset` indexes columns of `inter`.
    """
    gt_areas = np.asarray(gt_areas, dtype=np.float64)
    pred_areas = np.asarray(pred_areas, dtype=np.float64)
    # reshape(0, -1) cannot infer the column count from an empty array, so size the
    # GT-less case from pred_areas instead.
    inter = (np.zeros((0, len(pred_areas)), dtype=np.float64) if len(gt_areas) == 0
             else np.asarray(inter, dtype=np.float64).reshape(len(gt_areas), -1))
    subset = np.asarray(sorted(subset), dtype=np.int64)
    n_gt, n_pred = len(gt_areas), len(subset)

    # Edge cases, verbatim from compute_PRF.multilabel_metrics.
    if n_pred == 0 and n_gt > 0:
        return {"Objects Precision": 1.0, "Objects Recall": 0.0, "Objects F-measure": 0.0,
                "obj_detected_075_percentage": 0.0}
    if n_pred > 0 and n_gt == 0:
        return {"Objects Precision": 0.0, "Objects Recall": 1.0, "Objects F-measure": 0.0,
                "obj_detected_075_percentage": 0.0}
    if n_pred == 0 and n_gt == 0:
        return {"Objects Precision": 1.0, "Objects Recall": 1.0, "Objects F-measure": 1.0,
                "obj_detected_075_percentage": 1.0}

    sub_inter = inter[:, subset]
    sub_pred_areas = pred_areas[subset]
    f = f_matrix(sub_inter, gt_areas, sub_pred_areas)
    rows, cols = linear_sum_assignment(f.max() - f)     # same cost matrix as the vendored munkres

    tp = sub_inter[rows, cols].sum()
    pred_total, gt_total = sub_pred_areas.sum(), gt_areas.sum()
    precision = tp / pred_total if pred_total > 0 else 0.0
    recall = tp / gt_total if gt_total > 0 else 0.0
    denom = precision + recall
    f_measure = (2 * precision * recall / denom) if denom > 0 else 0.0
    detected = int((f[rows, cols] > obj_detect_threshold).sum())
    return {"Objects Precision": float(precision), "Objects Recall": float(recall),
            "Objects F-measure": float(f_measure),
            "obj_detected_075_percentage": detected / n_gt}


def oracle_subset(inter, gt_areas, pred_areas, metric="Objects F-measure"):
    """Greedy GT-dependent best subset: drop whichever instance helps most, until none do.

    This is a per-instance upper bound for any keep/drop gate on these exact masks. It is
    greedy, not exhaustive, so it is a LOWER bound on the true per-instance oracle -- which
    keeps it honest as a target: a gate beating it has genuinely beaten the greedy oracle.
    """
    keep = list(range(len(pred_areas)))
    best = score_subset(inter, gt_areas, pred_areas, keep)[metric]
    improved = True
    while improved and len(keep) > 0:
        improved = False
        candidate, candidate_score = None, best
        for j in keep:
            trial = [k for k in keep if k != j]
            value = score_subset(inter, gt_areas, pred_areas, trial)[metric]
            if value > candidate_score + 1e-12:
                candidate, candidate_score = j, value
        if candidate is not None:
            keep.remove(candidate)
            best, improved = candidate_score, True
    return keep, best


def merge_split_oracle(inter, gt_areas, pred_areas, metric="Objects F-measure", allow_drop=True):
    """Greedy oracle over MERGE and drop edits, not just drop.

    Instances are disjoint in the label map, so merging j and k is exact in this cache: the
    merged column is inter[:, j] + inter[:, k] and its area is pred_areas[j] + pred_areas[k].
    That matters because dropping an over-segmentation fragment buys precision at the cost of
    recall, whereas merging it into its sibling keeps both -- so the two edits have genuinely
    different ceilings, and comparing them says whether a method should suppress masks or
    repair them.

    Returns (groups, score) where groups is a list of merged index tuples.
    """
    groups = [(j,) for j in range(len(pred_areas))]

    def evaluate(gs):
        if not gs:
            return score_subset(inter, gt_areas, pred_areas, [])[metric]
        columns = np.stack([np.asarray(inter, dtype=np.float64)
                            .reshape(len(gt_areas), -1)[:, list(g)].sum(axis=1) for g in gs], axis=1)
        areas = np.array([sum(pred_areas[j] for j in g) for g in gs], dtype=np.float64)
        return score_subset(columns, gt_areas, areas, range(len(gs)))[metric]

    best = evaluate(groups)
    improved = True
    while improved and len(groups) > 1:
        improved = False
        candidate, candidate_score = None, best
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                trial = [g for i, g in enumerate(groups) if i not in (a, b)]
                trial.append(groups[a] + groups[b])
                value = evaluate(trial)
                if value > candidate_score + 1e-12:
                    candidate, candidate_score = ("merge", a, b), value
            if allow_drop:
                trial = [g for i, g in enumerate(groups) if i != a]
                value = evaluate(trial)
                if value > candidate_score + 1e-12:
                    candidate, candidate_score = ("drop", a, None), value
        if candidate is not None:
            action, a, b = candidate
            if action == "merge":
                merged = groups[a] + groups[b]
                groups = [g for i, g in enumerate(groups) if i not in (a, b)] + [merged]
            else:
                groups = [g for i, g in enumerate(groups) if i != a]
            best, improved = candidate_score, True
    return groups, best


def leave_one_out_utility(inter, gt_areas, pred_areas, metric="Objects F-measure"):
    """Per-instance delta: F(all) - F(all minus j). Positive means the instance earns its place."""
    full = list(range(len(pred_areas)))
    base = score_subset(inter, gt_areas, pred_areas, full)[metric]
    deltas = []
    for j in full:
        without = score_subset(inter, gt_areas, pred_areas, [k for k in full if k != j])[metric]
        deltas.append(base - without)
    return base, deltas


def row_arrays(row):
    """Pull the cached tables out of one exporter row."""
    n_gt, n_pred = row["gt_instances"], row["n_instances"]
    inter = (np.zeros((0, n_pred), dtype=np.float64) if n_gt == 0
             else np.asarray(row["contingency"], dtype=np.float64).reshape(n_gt, n_pred))
    return inter, np.asarray(row["gt_areas"], float), np.asarray(row["pred_areas"], float)
