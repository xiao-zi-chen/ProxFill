"""Check 281 selected numerical assertions in the paper against the run that produced it.

This is the check that caught a mislabelled column in an earlier draft: the prose and the
tables are written by hand, the artifacts are not, so the only way to know they agree is to
compare them mechanically. Tolerance is 0.02 pp, which is below the reporting precision.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

A = Path(__file__).resolve().parent / "results"
M = "Objects F-measure"
B = "Boundary F-measure"
F75 = "obj_detected_075_percentage"
checks: list[tuple[bool, str, float, float]] = []


def load(name):
    return json.loads((A / name).read_text(encoding="utf-8"))


def chk(label, claimed, actual, tol=0.02):
    checks.append((abs(claimed - actual) <= tol, label, claimed, actual))


def cell(doc, key, metric=M):
    return doc["summary"][key][metric] * 100


# --- Table 4: OSD-111 clean board -------------------------------------------------
b = load("final_board_osd111.json")["summary"]
for lbl, key, o, bd, f in (("UCN pub", "UCN|zeros|filter=on", 86.26, 67.38, 79.78),
                           ("UCN+ pub", "UCN+|zeros|filter=on", 87.28, 70.50, 82.45),
                           ("UCN+ fill", "UCN+|fill|filter=on", 89.53, 75.97, 87.90),
                           ("UCN+ ProxFill", "UCN+|gate8|filter=on", 90.05, 77.43, 87.81)):
    chk(f"T4 {lbl} Obj-F", o, b[key][M] * 100)
    chk(f"T4 {lbl} Bnd-F", bd, b[key][B] * 100)
    chk(f"T4 {lbl} F@75", f, b[key][F75] * 100)

# --- model scale, as quoted in the leaderboard caption and prose -------------------
sizes = load("model_sizes.json")
chk("DA-Fusion params (M)", 462, sizes["dafusion_30k"]["parameters"] / 1e6, tol=0.5)
chk("UCN ckpt params (M)", 42.7, sizes["ucn_checkpoint"]["parameters"] / 1e6, tol=0.05)

# --- leaderboard: four published checkpoints, before and after ProxFill ------------
# This is the paper's central table, so every cell and every delta is checked, including
# the deltas, which are printed rather than derived by the reader.
msm = load("msm_protocol_osd111.json")["summary"]
PAIRS = [
    ("MSMFormer", msm["MSMFormer|sev0|zeros"], msm["MSMFormer|sev0|gate8"],
     (79.54, 86.45, 82.81, 60.61, 79.41), (87.96, 89.83, 88.85, 75.72, 84.31)),
    ("UCN", b["UCN|zeros|filter=on"], b["UCN|gate8|filter=on"],
     (84.27, 88.42, 86.26, 67.38, 79.78), (86.93, 91.26, 89.03, 74.44, 85.47)),
    ("MSMFormer+", msm["MSMFormer+|sev0|zeros"], msm["MSMFormer+|sev0|gate8"],
     (87.07, 86.28, 86.50, 68.30, 80.55), (88.85, 89.25, 89.01, 76.21, 86.20)),
    ("UCN+", b["UCN+|zeros|filter=on"], b["UCN+|gate8|filter=on"],
     (87.18, 87.43, 87.28, 70.50, 82.45), (89.39, 90.75, 90.05, 77.43, 87.81)),
]
DELTAS = {"MSMFormer": (8.42, 3.38, 6.04, 15.11, 4.90),
          "UCN": (2.66, 2.84, 2.77, 7.06, 5.69),
          "MSMFormer+": (1.78, 2.97, 2.51, 7.91, 5.65),
          "UCN+": (2.21, 3.32, 2.77, 6.93, 5.36)}
COLS = ("Objects Precision", "Objects Recall", "Objects F-measure",
        "Boundary F-measure", "obj_detected_075_percentage")
for name, rec_pub, rec_pf, claim_pub, claim_pf in PAIRS:
    for k, vp, vf, dl in zip(COLS, claim_pub, claim_pf, DELTAS[name]):
        short = k.split()[-1][:6]
        chk(f"board {name} pub {short}", vp, rec_pub[k] * 100)
        chk(f"board {name} +PF {short}", vf, rec_pf[k] * 100)
        chk(f"board {name} delta {short}", dl, (rec_pf[k] - rec_pub[k]) * 100)

# --- merged robustness table: one grid run per dataset, all 12 cells paired --------
GRID = {
    "OSD": ("grid_osd111.json",
            {0:    ((86.19, 67.41), (88.66, 73.64), (89.17, 74.62)),
             0.05: ((84.34, 63.71), (88.29, 73.03), (89.19, 74.58)),
             0.1:  ((80.80, 58.27), (87.88, 71.46), (88.95, 74.05)),
             0.2:  ((69.98, 47.15), (86.88, 69.02), (88.85, 73.68))},
            (78.37, 56.38, 87.68, 71.17, 89.00, 74.10)),
    "OCID": ("grid_ocid_heldout.json",
             {0:    ((89.32, 78.81), (89.04, 79.75), (89.64, 79.64)),
              0.05: ((88.69, 76.52), (88.46, 78.70), (89.63, 79.55)),
              0.1:  ((88.18, 74.78), (87.64, 77.37), (89.62, 79.39)),
              0.2:  ((86.49, 70.17), (85.32, 73.83), (89.66, 79.04))},
             (87.79, 73.82, 87.14, 76.63, 89.64, 79.33)),
}
for ds, (fname, rows, macro) in GRID.items():
    d = load(fname)
    for sev, cells in rows.items():
        for (tau, lbl), (o_f, b_f) in zip(((0, "published"), (1e9, "fill"), (8, "ProxFill")),
                                          cells):
            chk(f"rob {ds}/{sev}/{lbl} Obj-F", o_f, cell(d, f"sev{sev:g}|tau{tau:g}"))
            chk(f"rob {ds}/{sev}/{lbl} Bnd-F", b_f, cell(d, f"sev{sev:g}|tau{tau:g}", B))
    # macro over the three degraded severities, as printed in the table's last row
    for i, (tau, lbl) in enumerate(((0, "published"), (1e9, "fill"), (8, "ProxFill"))):
        for j, metric in enumerate((M, B)):
            got = sum(cell(d, f"sev{s:g}|tau{tau:g}", metric) for s in (0.05, 0.1, 0.2)) / 3
            chk(f"rob {ds}/macro/{lbl} {'Obj' if j == 0 else 'Bnd'}", macro[i * 2 + j], got)

# --- Table 8: MSMFormer transfer --------------------------------------------------
m = load("msm_protocol_osd111.json")["summary"]
for st, h, sev, v in (("MSMFormer", "zeros", 0, 82.81), ("MSMFormer", "gate8", 0, 88.85),
                      ("MSMFormer", "fill", 0, 87.90), ("MSMFormer", "zeros", 0.1, 74.66),
                      ("MSMFormer", "zeros", 0.2, 68.30), ("MSMFormer", "gate8", 0.2, 88.22),
                      ("MSMFormer+", "zeros", 0, 86.50), ("MSMFormer+", "gate8", 0, 89.01),
                      ("MSMFormer+", "zeros", 0.2, 71.45), ("MSMFormer+", "gate8", 0.2, 89.18)):
    chk(f"T8 {st}/{h}/sev{sev}", v, m[f"{st}|sev{sev:g}|{h}"][M] * 100)

# --- Table 1: inpainting ablation -------------------------------------------------
for ds, f, rows in (("OSD", "inpaint_ablation_osd111.json",
                     ((0, "on", 88.82), (0, "off", 89.03), (0.05, "on", 88.96),
                      (0.05, "off", 88.71), (0.1, "on", 88.00), (0.1, "off", 87.78),
                      (0.2, "on", 80.45), (0.2, "off", 79.42))),
                    ("OCID", "inpaint_ablation_ocid200.json",
                     ((0, "on", 85.25), (0, "off", 85.16), (0.05, "on", 85.41),
                      (0.05, "off", 85.14), (0.1, "on", 85.25), (0.1, "off", 84.95),
                      (0.2, "on", 85.15), (0.2, "off", 84.51)))):
    d = load(f)
    for sev, inp, v in rows:
        chk(f"T1 {ds}/sev{sev}/{inp}", v, cell(d, f"sev{sev:g}|inpaint={inp}|filter=on"))

# --- Table 9: efficiency ----------------------------------------------------------
e = load("efficiency.json")
for lbl, stage, ms in (("ProxFill", "gated_fill (CPU)", 6.94), ("backbone", "backbone forward", 8.94),
                       ("clustering", "mean-shift clustering", 47.27),
                       ("filter", "depth-validity filter", 28.52)):
    chk(f"T9 {lbl}", ms, e["stages_ms"][stage]["mean"], tol=0.05)
chk("T9 pipeline total", 84.73, e["pipeline_ms_without_fill"], tol=0.05)
chk("T9 added params", 0, e["added_parameters"])

# --- Table 2: corruption calibration ----------------------------------------------
c = load("corruption_validation_osd.json")["severities"]["0.1"]
for lbl, k, field, v, tol in (("native comps", "native", "components", 49, .6),
                              ("calib comps", "sensor_calibrated", "components", 90, .6),
                              ("iid comps", "iid", "components", 14582, 1.),
                              ("native area", "native", "mean_area", 2017, 1.),
                              ("calib area", "sensor_calibrated", "mean_area", 1176, 1.),
                              ("iid area", "iid", "mean_area", 7, .6)):
    chk(f"T2 {lbl}", v, c[k][field], tol=tol)
chk("OSD native invalid %", 24.3, load("missing_stats_osd.json")["missing_fraction_percent"]["mean"], tol=.06)
chk("OCID native invalid %", 11.5, load("missing_stats_ocid.json")["missing_fraction_percent"]["mean"], tol=.06)

# --- Table 7 (new): tau sensitivity -----------------------------------------------
TAU_ROWS = {
    ("tau_sweep_ocid_arid10.json", "sev0"): [(0, 86.75), (2, 86.79), (4, 86.76), (6, 86.69),
                                             (8, 86.84), (10, 86.95), (12, 86.86), (16, 86.68),
                                             (24, 86.81), (1e9, 86.25)],
    ("tau_sweep_ocid_arid10.json", "sev0.2"): [(0, 83.94), (2, 85.44), (4, 85.95), (6, 86.23),
                                               (8, 86.64), (10, 86.72), (12, 86.64), (16, 85.70),
                                               (24, 84.42), (1e9, 76.54)],
    ("tau_sweep_osd111.json", "sev0"): [(0, 86.35), (2, 87.30), (4, 89.02), (6, 88.87),
                                        (8, 88.98), (10, 88.95), (12, 88.96), (16, 89.09),
                                        (24, 88.13), (1e9, 88.55)],
    ("tau_sweep_osd111.json", "sev0.2"): [(0, 70.29), (2, 84.23), (4, 88.08), (6, 88.91),
                                          (8, 88.84), (10, 88.81), (12, 88.45), (16, 87.95),
                                          (24, 86.81), (1e9, 87.09)],
}
for (fname, sev), pairs in TAU_ROWS.items():
    d = load(fname)
    tag = "ARID10" if "arid10" in fname else "OSD"
    for tau, v in pairs:
        chk(f"Ttau {tag}/{sev}/tau{tau:g}", v, cell(d, f"{sev}|tau{tau:g}"))

# --- Table (new): held-out subsets ------------------------------------------------
paths = load("ocid_path_index.json")["paths"]
rows = load("final_gated_ocid_full.json")["rows"]
groups: dict[str, list] = {}
for r in rows:
    p = paths[r["index"]]
    tag = "ARID20" if "ARID20" in p else ("YCB10" if "YCB10" in p else "ARID10")
    groups.setdefault(tag, []).append(r)
chk("subsets ARID20 n", 1066, len(groups["ARID20"]), tol=0)
chk("subsets YCB10 n", 504, len(groups["YCB10"]), tol=0)
for tag, sev, claimed in (("ARID20", 0, 0.32), ("ARID20", 0.2, 2.77),
                          ("YCB10", 0, 0.11), ("YCB10", 0.2, 3.92)):
    rs = groups[tag]
    d = np.mean([r[f"sev{sev:g}|tau8"][M] - r[f"sev{sev:g}|tau0"][M] for r in rs]) * 100
    chk(f"subsets {tag}/sev{sev} delta", claimed, d)

# --- noise floor quoted in the Setup section --------------------------------------
osd_runs = ["sweep_osd111.json", "tau_sweep_osd111.json",
            "repeat_osd_r1.json", "repeat_osd_r2.json", "repeat_osd_r3.json"]
for sev, mean_c, sd_c in ((0, 2.89, 0.17), (0.2, 17.79, 0.64)):
    v = np.array([cell(load(f), f"sev{sev:g}|tau8") - cell(load(f), f"sev{sev:g}|tau0")
                  for f in osd_runs])
    chk(f"noise OSD sev{sev} mean", mean_c, v.mean())
    chk(f"noise OSD sev{sev} sd", sd_c, v.std(ddof=1), tol=0.006)
ocid_runs = [f"repeat_ocid_r{i}.json" for i in (1, 2, 3)]
for sev, mean_c, sd_c in ((0, 0.17, 0.035), (0.2, 3.66, 0.094)):
    v = np.array([cell(load(f), f"sev{sev:g}|tau8") - cell(load(f), f"sev{sev:g}|tau0")
                  for f in ocid_runs])
    chk(f"noise OCID sev{sev} mean", mean_c, v.mean())
    chk(f"noise OCID sev{sev} sd", sd_c, v.std(ddof=1), tol=0.006)

# --- placement experiment: same invalid pixels, different 3D position ----------------
# Post-filter disabled, because it keys on z<=0 and would be inert for relocated variants.
sent = load("sentinel_nofilter_osd111.json")
for name, c_o, c_b, d_o, d_b in (("zeros", 81.65, 57.80, 70.19, 45.33),
                                 ("plane_median", 85.61, 67.32, 62.54, 39.25),
                                 ("shuffled", 86.09, 70.85, 64.04, 42.41),
                                 ("proxfill", 89.10, 74.34, 88.65, 72.94)):
    chk(f"place {name} clean Obj-F", c_o, cell(sent, f"sev0|{name}"))
    chk(f"place {name} clean Bnd-F", c_b, cell(sent, f"sev0|{name}", B))
    chk(f"place {name} +20 Obj-F", d_o, cell(sent, f"sev0.2|{name}"))
    chk(f"place {name} +20 Bnd-F", d_b, cell(sent, f"sev0.2|{name}", B))
# the two derived claims stated in the prose
chk("place relocate gain (clean)", 4.44,
    cell(sent, "sev0|shuffled") - cell(sent, "sev0|zeros"))
chk("place shuffled cost (+20)", 24.61,
    cell(sent, "sev0.2|proxfill") - cell(sent, "sev0.2|shuffled"))

# --- leaderboard: baselines reproduced in the earlier phase --------------------------
# These live outside qaf_artifacts/, so they were unaudited until now. Paths are relative
# to the repo root; the leaderboard is the table a reviewer reads first.
R = Path(__file__).resolve().parent / "baselines"
LB = ("Objects Precision", "Objects Recall", "Objects F-measure",
      "Boundary F-measure", "obj_detected_075_percentage")


def summ(fname, *path):
    d = json.loads((R / fname).read_text(encoding="utf-8"))["summary"]
    for p in path:
        d = d[p]
    return d


BASELINES = [
    ("ZISVFM", summ("zisvfm_osd_full.json"), (78.22, 74.55, 75.07, 51.18, 67.21)),
    ("MSMFormer", summ("msmformer_osd_full.json", "base"), (79.54, 86.45, 82.81, 60.61, 79.41)),
    ("UncOS", summ("uncos_osd_full.json"), (87.61, 85.85, 86.48, 81.01, 80.16)),
    ("MSMFormer+", summ("msmformer_osd_full.json", "refined"), (87.07, 86.28, 86.50, 68.30, 80.55)),
    ("UCN+BPR", summ("bpr_ucn_osd111_metrics.json", "refined"), (87.40, 88.28, 87.80, 78.84, 80.25)),
    ("DA-Fusion 10k", summ("dafusion_pilot10000_osd_corruption_shared.json",
                           "shared_evaluator", "clean"), (89.79, 87.98, 88.82, 80.15, 83.02)),
    ("DA-Fusion 30k", summ("dafusion_pilot30000_osd_clean_shared.json",
                           "shared_evaluator", "clean"), (90.77, 89.87, 90.26, 83.99, 86.28)),
]
for name, rec, claimed in BASELINES:
    for k, v in zip(LB, claimed):
        chk(f"LB {name} {k.split()[-1]}", v, rec[k] * 100)

bad = [c for c in checks if not c[0]]
print(f"audited {len(checks)} numbers asserted in the paper")
for _, lbl, claimed, actual in bad:
    print(f"  MISMATCH  {lbl:<30} paper {claimed}   record {actual:.3f}")
print("\nALL MATCH" if not bad else f"\n{len(bad)} mismatch(es)")

raise SystemExit(1 if bad else 0)
