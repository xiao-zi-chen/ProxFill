"""Audit new fixed-mask controls and generate appendix material from completed runs."""
from pathlib import Path
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "results"
OUT = ROOT / "regenerated_tables"
OUT.mkdir(exist_ok=True)
METRICS = ["Objects F-measure", "Boundary F-measure", "obj_detected_075_percentage"]
PATHS = [ART / f"matched_osd111_r{i}.json" for i in (1, 2, 3)] + [ART / "matched_ocid_heldout200.json"]
docs = [json.loads(p.read_text(encoding="utf-8")) for p in PATHS]
checks = 0
for path, doc in zip(PATHS, docs):
    assert doc["complete"] is True, path
    assert doc["protocol"]["tau"] == 8 and doc["protocol"]["post_filter"] is False
    assert len(doc["rows"]) == (111 if doc["protocol"]["dataset"] == "osd" else 200)
    assert len({r["index"] for r in doc["rows"]}) == len(doc["rows"])
    for key, summary in doc["summary"].items():
        for metric, value in summary.items():
            values = np.array([r[key][metric] for r in doc["rows"]])
            assert np.isfinite(values).all()
            assert np.isclose(np.mean(values), value, atol=1e-12, rtol=0)
            checks += 1
    for row in doc["rows"]:
        for geom in row["geometry"].values():
            assert geom["invalid_pixels"] == geom["filled_pixels"] + geom["remaining_zero_pixels"]
            if "ray_fit_max_error_px" in geom:
                assert geom["ray_fit_max_error_px"] <= 0.1
    if doc["protocol"]["dataset"] == "ocid":
        assert all("ARID20" in r["path"] or "YCB10" in r["path"] for r in doc["rows"])

osd, ocid = docs[:3], docs[3]
labels = [("zeros", "Unfilled zeros"), ("proxfill", r"\textsc{ProxFill}: local XYZ"),
          ("nearest_ray", "Nearest depth, target ray"),
          ("shuffle_xyz", "Shuffled XYZ triplets"), ("shuffle_ray", "Shuffled depth, target ray")]


def cells(runs, variant, show_sd):
    rendered = []
    for sev in (0, 0.2):
        for metric in METRICS:
            values = [100*r["summary"][f"sev{sev:g}|{variant}"][metric] for r in runs]
            mu = np.mean(values)
            rendered.append(rf"${mu:.2f}\!\pm\!{np.std(values, ddof=1):.2f}$" if show_sd else f"{mu:.2f}")
    return rendered


lines = [r"\begin{table}[H]", r"\centering\small", r"\setlength{\tabcolsep}{2.5pt}",
         r"\caption{Controls with identical fill masks. OSD cells are mean $\pm$ sample standard deviation across three inference runs on all 111 frames. OCID uses 200 uniformly spaced ARID20/YCB10 frames and one run. All scores are percentages; the depth-validity filter is off throughout.}",
         r"\label{tab:matched-controls}", r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"& \multicolumn{3}{c}{Clean} & \multicolumn{3}{c}{$+20\%$ missing} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Placement & Obj-F & Bnd-F & F@75 & Obj-F & Bnd-F & F@75 \\", r"\midrule",
         r"\multicolumn{7}{l}{\textit{OSD-111, three inference repetitions}} \\"]
for variant, label in labels:
    lines.append(label + " & " + " & ".join(cells(osd, variant, True)) + r" \\")
lines += [r"\midrule", r"\multicolumn{7}{l}{\textit{OCID held out, 200 frames}} \\"]
for variant, label in labels:
    if variant in ("zeros", "proxfill", "shuffle_xyz"):
        lines.append(label + " & " + " & ".join(cells([ocid], variant, False)) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "matched_controls.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

section = r"""\clearpage
\section{Locality with an identical fill mask}
\label{app:matched-controls}

The preceding shuffled-depth experiment moves the zeros that remain after filling.
To isolate spatial assignment, we now freeze ProxFill's filled-pixel set
$T=\{p:z_p\le0,\ d(p)\le8\}$ before constructing any control. Every filled
variant changes exactly $T$: valid measurements and the unfilled hole interiors
remain bitwise unchanged. The input RGB, checkpoint and corruption are shared.

\paragraph{Two matched contrasts.} Shuffling the copied XYZ triplets only within
$T$ preserves the full multiset of three-dimensional points while breaking the
association between a point and its neighbouring image region. A second pair
backprojects either the nearest-neighbour depths or a permutation of those same
positive depths onto the target camera rays. Within this pair, both the fill mask
and depth multiset are identical, and only the depth-to-ray assignment changes.
These interventions retain the original zeros outside $T$.

\input{appendix_tables/matched_controls}

\paragraph{What the controls establish.} On OSD, ray-projected nearest depth and
copied local XYZ give similar accuracy, while both shuffled variants lose ground,
especially with added missing depth. This supports the importance of local
image--geometry correspondence; it does not show that copying the source ray is
necessary. A global permutation is a deliberately strong nonlocal perturbation,
so this comparison does not establish optimality over other local completion rules.

\paragraph{Calibration and repetition.} The OSD camera-ray fit is checked against
valid input points on every frame (maximum residual below $0.1$ pixel). The OCID
organized clouds do not satisfy this pinhole fit to that tolerance, so we report
only the exact XYZ-copy and triplet-shuffle contrast there. No approximate ray
control is treated as exact. The three OSD runs keep the corruption, permutation
and clustering seeds fixed; their standard deviations measure inference variation,
not uncertainty over possible shuffles or scene sampling. No parameter is retuned.
"""
(OUT / "matched_controls_section.tex").write_text(section, encoding="utf-8")
report = {"source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in PATHS},
          "audited_summary_means": checks, "frames_per_run": [len(d["rows"]) for d in docs],
          "osd_mean": {k: {m: float(np.mean([r["summary"][k][m] for r in osd])) for m in METRICS} for k in osd[0]["summary"]},
          "ocid_summary": ocid["summary"], "numeric_cells": 78}
(OUT / "matched_controls_provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
(OUT / "matched_controls_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"PASS: {checks} recorded means audited; matched-controls appendix generated.")
