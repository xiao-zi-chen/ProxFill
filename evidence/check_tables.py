"""Aggregate measurements in the order of the preprint tables. NumPy only."""
import csv
import json
from pathlib import Path

import numpy as np

from cluster import cluster_ci

HERE = Path(__file__).resolve().parent
OBJ, BND = "Objects F-measure", "Boundary F-measure"
F = (OBJ, BND)
BOARD = ("Objects Precision", "Objects Recall", OBJ, BND, "obj_detected_075_percentage")
T = json.loads((HERE / "paper_cells.json").read_text(encoding="utf-8"))
REPORT = []


def load(name):
    return json.loads((HERE / f"{name}.json").read_text(encoding="utf-8"))


def rows(name, n):
    data = load(name)
    result = data["rows"]
    if not data.get("complete", True) or len(result) != n:
        raise ValueError(f"Expected {n} complete records in {name}")
    return result


def means(records, key, metrics=F):
    return 100 * np.mean([[r[key][k] for k in metrics] for r in records], axis=0)


def compare(number, data):
    printed = T[str(number)]
    count = 0
    for i, (got, want) in enumerate(zip(data, printed, strict=True), 1):
        for j, (x, y) in enumerate(zip(np.asarray(got).ravel(), want, strict=True), 1):
            places = len(y.split(".")[1])
            if not np.isfinite(x) or abs(float(x) - float(y)) > .5 * 10 ** -places + 1e-9:
                raise ValueError(f"Table {number}, numeric row {i}, cell {j}: {x} vs printed {y}")
            REPORT.append((number, i, j, y, f"{x:.9f}"))
            count += 1
    print(f"Table {number:2d}    {count:3d} printed values verified")


def main_tables():
    board = rows("original/results/final_board_osd111", 111)
    msm = rows("original/results/msm_protocol_osd111", 111)
    result = []
    for model in ("MSMFormer", "UCN", "MSMFormer+", "UCN+"):
        scores = []
        for method in ("zeros", "gate8"):
            if model.startswith("UCN"):
                scores.append(means(board, f"{model}|{method}|filter=on", BOARD))
            else:
                scores.append(means(msm, f"{model}|sev0|{method}", BOARD))
        # The manuscript reports differences of the two displayed rows.
        result.extend([*scores, np.round(scores[1], 2) - np.round(scores[0], 2)])
    compare(4, result)
    osd = rows("original/results/grid_osd111", 111)
    ocid = rows("original/results/grid_ocid_heldout", 1570)
    result = [[means(sample, f"sev{s:g}|tau{tau}") for sample in (osd, ocid)
               for tau in ("0", "1e+09", "8")] for s in (0, .05, .1, .2)]
    # Macro averages the three nonzero removal levels.
    compare(5, result + [np.mean(result[1:], axis=0)])
    return ocid


def osd_controls():
    runs = [rows(f"controls/classical_osd111_seed{i}", 111) for i in (17, 18, 19)]
    frames = [r["frame"] for r in runs[0]]
    if len(set(frames)) != 111 or any([r["frame"] for r in x] != frames for x in runs):
        raise ValueError("OSD frames do not align")
    all_rows = sum(runs, [])

    def paired(method, flag):
        return [means(all_rows, f"sev{s}|{method}|filter={flag}") for s in ("0", "0.2")]

    scores = [paired(m, f) for m in ("zeros", "proxfill") for f in ("on", "off")]
    crossed = sum([rows(f"controls/reference_{i}", 222) for i in (17, 18, 19)], [])
    effects = []
    for s in (0, .2):
        items = [r["scores"] for r in crossed if r["severity"] == s]
        a, b, c, d = (means(items, name) for name in
                      ("zeros|zeros", "zeros|proxfill", "proxfill|zeros", "proxfill|proxfill"))
        effects.append([c - a, d - c, d - a, d - c - b + a])
    compare(6, scores + list(np.transpose(effects, (1, 0, 2))))
    compare(22, [paired(m, "on") for m in ("zeros", "proxfill", "nearest_all", "nearest_ray",
                                          "telea_all", "telea_gate", "rgb_guided_gate")])
    diagnostics = [r["diagnostics"]["sev0.2"] for r in runs[0]]
    compare(24, [[100 * np.mean([r[k][area] for r in diagnostics]) for k in ("native", "added", "corrupted")]
                 for area in ("object", "background", "object_boundary_band3", "object_interior",
                              "observable_depth_edge_band3")])
    timing = rows("controls/factorial_timing", 240)
    compare(28, [[np.mean([r[key] for r in timing if r["fill"] == fill and r["filtering"] == filtering])
                  for key in ("fill_ms", "filter_ms", "total_ms")]
                 for fill in (False, True) for filtering in (True, False)])
    with (HERE / "controls/geometry.csv").open(encoding="utf-8-sig") as file:
        geom = [r for r in csv.DictReader(file) if r["region"] == "all"]
    compare(29, [[np.mean([float(r[k]) for r in geom if r["method"] == method])
                  for k in ("axial_mae_mm", "xyz_mean_error_mm")]
                 for method in ("zeros", "proxfill", "nearest_ray")])
    seq = rows("sensors/osd111_sequential", 111)
    result = []
    for key in ("dilate0", "dilate1", "dilate2", "dilate4", "dilate4_noise1pct"):
        frac = 100 * np.mean([r["diagnostics"][key]["added_fraction_original_valid"] for r in seq])
        result.append([frac, *np.ravel([means(seq, f"{key}|{m}|filter={f}")
                                       for f in ("on", "off") for m in ("zeros", "proxfill")])])
    compare(30, result)


def transfer(grid):
    runs = [rows(f"controls/arid10_to_ocid200_canonical_seed{i}", 200) for i in (17, 18, 19)]
    osd = rows("controls/arid10_to_osd111_seed17", 111)
    result = []
    for sample in (sum(runs, []), osd):
        for s in ("0", "0.2"):
            frac = np.mean([r["diagnostics"][f"sev{s}"]["actual_added_fraction_of_valid"] for r in sample])
            result.append([100 * frac, *means(sample, f"sev{s}|zeros|filter=on"),
                           *means(sample, f"sev{s}|proxfill|filter=on")])
    compare(23, result)
    paths = load("original/results/ocid_path_index")["paths"]
    for run in runs:
        if any(paths[r["index"]].removeprefix("OCID-dataset/") != r["path"] for r in run):
            raise ValueError("OCID indices changed")
    if any([x["path"] for x in run] != [x["path"] for x in runs[0]] for run in runs):
        raise ValueError("OCID frames do not align across seeds")

    def ci(size, subset, s, metric, mode="frame_weighted"):
        if size == 1570:
            names = [paths[r["index"]].removeprefix("OCID-dataset/") for r in grid]
            delta = [r[f"sev{s}|tau8"][metric] - r[f"sev{s}|tau0"][metric] for r in grid]
        else:
            names = [r["path"] for r in runs[0]]
            delta = np.mean([[r[f"sev{s}|proxfill|filter=on"][metric] -
                              r[f"sev{s}|zeros|filter=on"][metric] for r in run] for run in runs], axis=0)
        indices = [i for i, name in enumerate(names) if name.startswith(subset)]
        groups = ["/".join(k for k in names[i].split("/")[:-2] if k not in ("top", "bottom"))
                  for i in indices]
        if len(set(groups)) != {"": 50, "ARID20": 26, "YCB10": 24}[subset]:
            raise ValueError("Unexpected OCID cluster count")
        report = cluster_ci([delta[i] for i in indices], groups)
        return [report[mode + "_delta_pp"], *report[mode + "_ci95_pp"]]

    compare(27, [ci(1570, "", 0, OBJ), ci(1570, "", 0, OBJ, "equal_cluster"),
                 ci(1570, "", .2, OBJ), ci(1570, "", .2, BND), ci(1570, "YCB10", 0, OBJ),
                 ci(200, "", 0, OBJ), ci(200, "", .2, OBJ)] +
            [ci(200, collection, s, m) for collection in ("ARID20", "YCB10") for s in (0, .2) for m in F])
    result = []
    for name, n in (("osd", 111), ("ocid", 200)):
        sample = rows("controls/matched20_" + name, n)
        cfg = load("controls/matched20_" + name)["protocol"]
        if ([r["frame"] for r in sample] != cfg["target_frames"]
                or set(cfg["source_frames"]) & set(cfg["target_frames"])
                or len(set(cfg["source_frames"])) != 120 or len(set(cfg["target_frames"])) != n):
            raise ValueError("Invalid transfer split")
        if any(not r["original_prefix_nested"] or r["removed"] < int(r["valid"] * .2) for r in sample):
            raise ValueError("Extended placement budget failed")
        frac = np.mean([r["removed"] / r["valid"] for r in sample])
        for f in ("on", "off"):
            metrics = [means([r[m] for r in sample], f) for m in ("zero", "proxfill")]
            result.append(([100 * frac] if f == "on" else []) + list(np.ravel(metrics)))
    compare(39, result)
    sample = rows("controls/verified_material_pairs", 4)
    compare(40, [[100 * np.mean([r[k + "_" + area] for r in sample])
                  for area in ("whole", "object", "outside")] for k in ("observed", "generated")])


def housecat():
    extra = rows("controls/housecat_local", 200)
    results, changes = [], []
    for res in ("native", "vga"):
        data = rows(f"controls/housecat100_{res}_seed17", 100)
        local = [r["new_metrics"] for r in extra if r["resolution"] == res]
        if len(local) != 100:
            raise ValueError("HouseCat6D resolution missing")
        results.append([means(local if m in ("nearest_ray", "telea_gate", "rgb_guided_gate") else data,
                              m + "|filter=on") for m in ("zeros", "fixed8", "nearest_ray", "telea_gate",
                                                        "rgb_guided_gate", "unconditional",
                                                        "scaled_native8", "scaled_vga8")])
        for scene in sorted({r["scene"] for r in data}):
            sample = [r for r in data if r["scene"] == scene]
            changes.append([means(sample, k + "|filter=on") - means(sample, "zeros|filter=on")
                            for k in ("fixed8", "scaled_native8", "scaled_vga8")])
    compare(25, np.transpose(results, (1, 0, 2)))
    compare(26, changes)


def tof():
    cal = [rows(f"sensors/calibration_{i}", 52) for i in range(20260917, 20260922)]
    factorial = [rows(f"sensors/tof_{i}", 52) for i in range(20260917, 20260922)]
    methods = ("zeros", "proxfill8", "angular_control")

    def both(sample, method):
        return np.array([means(sample, f"{method}|filter={f}") for f in ("on", "off")])

    compare(31, [both(cal[0], m) for m in methods])
    compare(32, [both(s, "proxfill8") - both(s, "zeros") for s in cal])
    compare(33, [[means([r for r in cal[0] if r["scene"] == j], m + "|filter=on") for m in methods]
                 for j in range(1, 14)])
    compare(37, [both(sum(cal, []), m) for m in methods])
    compare(38, [both(sum(factorial, []), m) for m in
                 ("inverse_zeros", "zeros", "inverse_proxfill8", "proxfill8")])


def outdoor():
    scans = rows("sensors/lidar74", 74)
    locality = rows("sensors/locality", 74)
    conditions = load("sensors/locality")["conditions"]
    errors, controls = [], []
    with np.load(HERE / "sensors/lidar_quantiles.npz", allow_pickle=False) as hist:
        for n in (50, 74):
            for idx, cond in enumerate(conditions):
                obs = [r["conditions"][cond]["copy_euclidean_m"] for r in scans[:n]]
                count = sum(r["n"] for r in obs)
                cumulative = np.cumsum(hist[f"n{n}_{cond}"])
                if cumulative[-1] != count:
                    raise ValueError("Pooled target count differs from histogram")

                def quantile(p):
                    rank = (count - 1) * p
                    bins = np.searchsorted(cumulative, [int(rank), int(np.ceil(rank))], side="right")
                    if bins.max() >= 2000001:
                        raise ValueError("Quantile outside the stored two-metre range")
                    return (bins[0] + (rank % 1) * (bins[1] - bins[0])) / 1e6

                errors.append([quantile(.5), sum(r["sum"] for r in obs) / count, quantile(.95),
                               np.sqrt(sum(r["sum_sq"] for r in obs) / count)])
                if idx >= 2:
                    stats = [r["conditions"][idx]["all_held"] for r in locality[:n]]
                    pooled = [np.average([r[j]["mean"] for r in stats], weights=[r[j]["n"] for r in stats])
                              for j in range(5)]
                    controls.append([*pooled[:2], min(pooled[2:]), max(pooled[2:])])
    compare(34, errors)
    compare(35, controls)
    semantic = rows("sensors/semantickitti", 750)
    ious = []
    for cond in ["native", *conditions]:
        scores = []
        for method in ("zero", "local_copy", "target_ray"):
            group = [r for r in semantic if r["condition"] == cond and r["variant"] == method]
            if len({r["frame"] for r in group}) != 50:
                raise ValueError(f"Incomplete SemanticKITTI group {cond} {method}")
            mat = np.sum([r["confusion"] for r in group], axis=0)
            mat[:, 0] = 0  # Columns are ground truth. Ignore unlabeled targets.
            union = mat.sum(0) + mat.sum(1) - mat.diagonal()
            scores.append(100 * np.mean(mat.diagonal()[1:] / np.maximum(1, union[1:])))
        ious.append(scores)
    compare(36, ious)


def main():
    REPORT.clear()
    grid = main_tables()
    osd_controls()
    transfer(grid)
    housecat()
    tof()
    outdoor()
    if set(T) != {str(row[0]) for row in REPORT}:
        raise RuntimeError("Missing table checks")
    dest = HERE.parent / "runs"
    dest.mkdir(exist_ok=True)
    with (dest / "cells.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "numeric_row", "numeric_column", "printed", "recomputed"])
        w.writerows(sorted(REPORT))
    print(f"PASS: {len(REPORT)} numeric cells across {len(T)} tables. See runs/cells.csv")


if __name__ == "__main__":
    main()
