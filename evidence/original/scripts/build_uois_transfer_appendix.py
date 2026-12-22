"""Create an independently checked table for the new UOIS-Net-3D transfer runs."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "results"
OUT = ROOT / "regenerated_tables"
OUT.mkdir(exist_ok=True)
paths = [ART / "uois_osd111.json", ART / "uois_ocid_heldout200.json"]
docs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
metrics = ["Objects F-measure", "Boundary F-measure", "obj_detected_075_percentage"]
checks = 0
receipt = json.loads((ART / "uois_official_weights_receipt.json").read_text())
weights = {r["name"]: r["sha256"] for r in receipt["members"]}
for doc, expected in zip(docs, [111, 200]):
    assert doc["complete"] and len(doc["rows"]) == expected
    protocol = doc["protocol"]
    assert protocol["taus"] == [0, 8, 1e9]
    assert protocol["dsn_checkpoint_sha256"] == weights["DepthSeedingNetwork_3D_TOD_checkpoint.pth"]
    assert protocol["rrn_checkpoint_sha256"] == weights["RRN_OID_checkpoint.pth"]
    assert protocol["y_coordinate_multiplier"] == -1
    if protocol["dataset"] == "ocid":
        assert all("ARID20" in r["path"] or "YCB10" in r["path"] for r in doc["rows"])
    for key, values in doc["summary"].items():
        for metric, mean in values.items():
            scores = np.array([r[key][metric] for r in doc["rows"]])
            assert np.isfinite(scores).all()
            assert np.isclose(scores.mean(), mean, rtol=0, atol=1e-12)
            checks += 1

lines = [r"\begin{table}[H]", r"\centering\small", r"\setlength{\tabcolsep}{6pt}",
         r"\caption{Transfer to the official UOIS-Net-3D depth-seeding pipeline. Each block uses the same fixed weights and paired inputs; $\tau=8$ is inherited from OCID ARID10. OSD uses all 111 frames; OCID uses 200 evenly spaced held-out ARID20/YCB10 frames. These are single-run percentages.}",
         r"\label{tab:uois-transfer}", r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"& \multicolumn{3}{c}{Clean} & \multicolumn{3}{c}{$+20\%$ missing} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Depth handling & Obj-F & Bnd-F & F@75 & Obj-F & Bnd-F & F@75 \\", r"\midrule"]
for idx, doc in enumerate(docs):
    for stage, title in [("dsn_imp", "Depth seeding + initial mask processing"),
                         ("uois3d_oid", "Full pipeline with RGB refinement")]:
        name = "OSD-111" if idx == 0 else "OCID held out (200)"
        lines.append(r"\multicolumn{7}{l}{\textit{" + name + ": " + title + r"}} \\")
        for tau, label in [(0, "Unfilled zeros"), (8, r"\textsc{ProxFill}, $\tau=8$"), (1e9, "Unconditional fill")]:
            cells = [f"{100*doc['summary'][f'sev{sev:g}|tau{tau:g}|{stage}'][m]:.2f}"
                     for sev in [0, 0.2] for m in metrics]
            lines.append(label + " & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines += [r"\end{tabular}", r"\end{table}"]
(OUT / "uois_transfer.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")

section = r"""\clearpage
\section{Transfer to an independent depth-seeding pipeline}
\label{app:uois-transfer}

UOIS-Net-3D \citep{xie2021uoisnet} provides a different pipeline from UCN and
MSMFormer: a depth-seeding network predicts foreground and centre offsets in 3D,
initial mask processing cleans the clusters, and a separate RGB network refines
the regions. We evaluate both the processed depth masks and the final RGB-refined
output, with the same depth intervention applied before the depth-seeding network.

\input{appendix_tables/uois_transfer}

\paragraph{Weights and settings.} We use the authors' released TOD-trained depth
seeding checkpoint and OID-trained RGB refinement checkpoint. The settings follow
the official example notebook: feature dimension $64$, $200$ mean-shift seeds,
$10$ iterations, bandwidth $0.02$, connected-component tolerance $0.05$, subsampling
factor $5$, and minimum cluster size $500$ pixels. Initial masks use the published
$9\times9$ opening/closing and largest-component processing; refinement uses
$224\times224$ crops with padding fraction $0.25$. Final closing is off for the
OID checkpoint. These predictor settings are held fixed for every depth policy.

\paragraph{Input and comparison boundaries.} RGB uses the official ImageNet
normalization. The organized clouds are in metres; their Y coordinate is reversed
to match the depth-seeding model's documented X-right, Y-up, Z-forward convention.
This conversion is shared by all variants. No additional UCN depth-validity filter
is applied. Ground-truth annotations enter only the common segmentation evaluator.
The corruption, frame selection and $\tau=8$ rule follow the preceding held-out
protocol; nothing is fitted to these frames. Absolute scores should be compared
within each block, since the pipelines use different training and post-processing.

%%RESULTS%%

"""
osd = docs[0]["summary"]
def score(sev, tau):
    return osd[f"sev{sev:g}|tau{tau:g}|uois3d_oid"]["Objects F-measure"] * 100
findings = (r"\paragraph{A conditional gain.} In the full OSD pipeline, clean Object-F changes from "
            + f"${score(0,0):.2f}$ to ${score(0,8):.2f}$, whereas at "
            + r"$+20\%$ missing depth it changes from "
            + f"${score(.2,0):.2f}$ to ${score(.2,8):.2f}$. "
            + "Thus the strong recovery under degraded depth does not imply a gain in every clean-input metric. "
            + "The single runs do not quantify inference variability.")
section = section.replace("%%RESULTS%%", findings)
(OUT / "uois_transfer_section.tex").write_text(section, encoding="utf-8")
report = {"source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
          "audited_summary_means": checks, "numeric_cells": 72,
          "official_checkpoint_sha256": weights,
          "datasets": {d["protocol"]["dataset"]: d["summary"] for d in docs}}
(OUT / "uois_transfer_provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
(OUT / "uois_transfer_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"PASS: {checks} UOIS-Net-3D means audited against per-frame scores and official weight hashes.")
