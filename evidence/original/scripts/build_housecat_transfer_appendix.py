"""Report all metrics from the predetermined five-scene HouseCat6D diagnostic."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "results"
OUT = ROOT / "regenerated_tables"
OUT.mkdir(exist_ok=True)
paths = [ART / f"housecat_pilot100_vga_r{i}.json" for i in (1, 2, 3)] + [ART / "housecat_pilot100_native.json"]
docs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
metrics = ["Objects F-measure", "Boundary F-measure", "obj_detected_075_percentage"]
selection = json.loads((ART / "housecat6d_eval_manifest.json").read_text())
expected = {(scene, frame) for scene, ids in selection["pilot_frame_ids"].items() for frame in ids}
checks = 0
for doc in docs:
    assert doc["complete"] and len(doc["rows"]) == 100
    assert {(r["scene"], r["frame"]) for r in doc["rows"]} == expected
    assert doc["protocol"]["taus"] == [0, 8, 1e9]
    assert doc["protocol"]["filter_threshold"] == 0.8
    for key, vals in doc["summary"].items():
        for metric, mean in vals.items():
            scores = np.array([r[key][metric] for r in doc["rows"]])
            assert np.isfinite(scores).all()
            assert np.isclose(scores.mean(), mean, atol=1e-12, rtol=0)
            checks += 1
    for scene, summary in doc["per_scene"].items():
        rows = [r for r in doc["rows"] if r["scene"] == scene]
        assert len(rows) == 20
        for key, vals in summary.items():
            for metric, mean in vals.items():
                assert np.isclose(np.mean([r[key][metric] for r in rows]), mean, atol=1e-12, rtol=0)
                checks += 1
assert all(d["protocol"]["resolution"] == "vga" for d in docs[:3])
assert docs[-1]["protocol"]["resolution"] == "native"

lines = [r"\begin{table}[H]", r"\centering\small", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{HouseCat6D: a fixed 100-frame diagnostic subset (20 frames per test scene). VGA cells show mean $\pm$ sample standard deviation over three runs; native-resolution cells are one run. No setting is selected on these results. The filter threshold is inherited from OSD; ``off'' uses the same predictions before filtering. Scores are percentages.}",
         r"\label{tab:housecat-transfer}", r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"& \multicolumn{3}{c}{$640\times480$, three runs} & \multicolumn{3}{c}{$1096\times852$, one run} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Policy / filter & Obj-F & Bnd-F & F@75 & Obj-F & Bnd-F & F@75 \\", r"\midrule"]
for tau, label in [(0, "Zeros"), (8, r"\textsc{ProxFill}"), (1e9, "Full fill")]:
    for flag in ["off", "on"]:
        key = f"tau{tau:g}|filter={flag}"
        values = np.array([[d["summary"][key][m]*100 for m in metrics] for d in docs[:3]])
        cells = [rf"${mu:.2f}\!\pm\!{sd:.2f}$" for mu, sd in zip(values.mean(0), values.std(0, ddof=1))]
        cells += [f"{docs[-1]['summary'][key][m]*100:.2f}" for m in metrics]
        lines.append(label + " / " + flag + " & " + " & ".join(cells) + r" \\")
lines += [r"\midrule", r"\multicolumn{7}{l}{\textit{Per-scene change: ProxFill minus zeros, filter on}} \\"]
for scene in sorted(selection["pilot_frame_ids"]):
    cells = []
    for group in [docs[:3], docs[-1:]]:
        for m in metrics:
            delta = np.mean([d["per_scene"][scene]["tau8|filter=on"][m] - d["per_scene"][scene]["tau0|filter=on"][m] for d in group])*100
            cells.append(f"${delta:+.2f}$")
    lines.append("Scene " + scene[-1] + " & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "housecat_transfer.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")

section = r"""\clearpage
\section{An external dataset with non-uniform transfer}
\label{app:housecat-transfer}

HouseCat6D \citep{jung2024housecat6d} supplies different objects and capture scenes.
We use the released instance masks to score full-frame segmentation of the annotated
objects. Before inference, we select $20$ evenly spaced frame indices from each of
the five official test scenes. This $100$-frame diagnostic is a subset of the
$2{,}929$ test frames, and is not reported as the full test split.

\input{appendix_tables/housecat_transfer}

\paragraph{Inputs and fixed choices.} The predictor receives the complete RGB image
and measured depth; rendered ground-truth depth, pose labels and instance crops are
not used as inputs. Depth is converted from millimetres to metres and backprojected
with the supplied intrinsics. In the instance map, background value $255$ is mapped
to zero and object IDs are checked against scene metadata. The VGA condition uses
area resizing for RGB, nearest-neighbour resizing for depth and labels, and scaled
pixel-centre intrinsics. The native condition keeps the released resolution.
Both use the same UCN checkpoint and $\tau=8$ pixels; the filter threshold $0.8$
is carried over from OSD and is also ablated without another model call.

\paragraph{A limit to uniform transfer.} The VGA results improve the fraction of
detected objects but reduce Boundary-F; Object-F changes also differ across scenes
and filter settings. At native resolution, Object-F and detection improve in all
five scenes, while Boundary-F still decreases in Scene 5. The larger native-resolution
gain illustrates that resolution is part of the method's operating conditions:
keeping $\tau=8$ after resizing changes the radius relative to the original image.
This comparison does not isolate that radius change from changes in the predictor's
image features. No synthetic corruption is added in either condition.

\paragraph{Uncertainty and task scope.} The three VGA runs measure inference
variation at fixed frame selection and seeds. Nearby frames within a scene are
dependent, and five scenes provide limited independent coverage; these standard
deviations are not scene-level confidence intervals. The masks originate from a
pose dataset, so these results specifically measure the released annotated objects
in full images. No threshold or checkpoint is selected using this diagnostic.
"""
(OUT / "housecat_transfer_section.tex").write_text(section, encoding="utf-8")
report = {"source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
          "audited_summary_means": checks, "numeric_cells": 84,
          "selected_frames": 100, "test_split_frames": 2929, "test_scenes": 5,
          "selection_manifest_sha256": hashlib.sha256((ART / "housecat6d_eval_manifest.json").read_bytes()).hexdigest()}
(OUT / "housecat_transfer_provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
(OUT / "housecat_transfer_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"PASS: {checks} overall/per-scene means audited; all 100 preselected frames verified.")
