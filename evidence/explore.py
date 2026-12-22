"""Generate a single-file viewer for the paired observations in Tables 5 and 39."""
import csv
import json
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "runs"
METRICS = ["Objects F-measure", "Boundary F-measure"]


def load(name):
    return json.loads((HERE / (name + ".json")).read_text(encoding="utf-8"))


def build():
    splits = json.loads((HERE.parent / "experiments/splits.json").read_text(encoding="utf-8"))
    ocid = load("original/results/ocid_path_index")["paths"]
    groups = {}
    for short, name in (("OSD", "osd111"), ("OCID", "ocid_heldout")):
        grid = load("original/results/grid_" + name)
        for s in (0, .05, .1, .2):
            key = f"Table 5 · {short} · {s:.0%} requested"
            sample = groups[key] = []
            for row in grid["rows"]:
                index = row["index"]
                label = splits["osd"][index]["path"] if short == "OSD" else ocid[index].removeprefix("OCID-dataset/")
                sample.append([label, *[100 * row[f"sev{s:g}|tau{t}"][m] for m in METRICS for t in (0, 8)]])
    for short in ("osd", "ocid"):
        data = load("controls/matched20_" + short)
        for flag in ("on", "off"):
            key = f"Table 39 · {short.upper()} · filter {flag}"
            groups[key] = [[r["frame"], *[100 * r[t][flag][m] for m in METRICS for t in ("zero", "proxfill")]]
                           for r in data["rows"]]
    return groups


def main():
    OUT.mkdir(exist_ok=True)
    groups = build()
    with (OUT / "paired.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "frame", "original_object_f", "proxfill_object_f",
                    "original_boundary_f", "proxfill_boundary_f"])
        for group, items in groups.items():
            for row in items:
                w.writerow([group] + row)
    html = (HERE / "explorer.html").read_text(encoding="utf-8")
    # JSON values are emitted as text nodes. Escape the script delimiter during serialization.
    payload = json.dumps(groups, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (OUT / "explorer.html").write_text(html.replace("__DATA__", payload), encoding="utf-8")
    # The OCID panel uses a different selection than the 1,570-frame grid.
    with (OUT / "figure4.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panel", "sample", "condition", "frames", "object_f"])
        for panel, dataset, name, n, expected in [
            ("a", "OSD", "original/results/sweep_osd111", 111, (70.31, 88.52)),
            ("b", "OCID", "controls/sweep_ocid400", 400, (86.02, 89.75)),
            ("c", "OSD", "original/results/msm_protocol_osd111", 111, (68.30, 71.45, 88.22, 89.18))]:
            data = load(name)
            if len(data["rows"]) != n:
                raise ValueError("Unexpected sweep size")
            ends = []
            for k in data["summary"]:
                if ("|tau" in k and k.split("|tau")[-1] in ("0", "8")) or k.endswith(("|gate8", "|zeros")):
                    val = 100 * fmean(r[k][METRICS[0]] for r in data["rows"])
                    w.writerow([panel, dataset, k, n, val])
                    if "sev0.2|" in k:
                        ends.append(round(val, 2))
            if sorted(ends) != sorted(expected):
                raise ValueError(f"Figure 4 panel {panel} differs from the recorded endpoints")
    print(f"PASS: {sum(map(len, groups.values())):,} paired rows. Open runs/explorer.html offline.")


if __name__ == "__main__":
    main()
