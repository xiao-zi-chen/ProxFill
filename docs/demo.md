# Reproduce the window in Figure 3

The small interactive example in [index.html](index.html) reproduces [Figure 3](https://arxiv.org/pdf/2612.37311#page=6) using the first row of the native OSD gallery in Appendix A. It is a selected illustration. Figure 1 uses a different condition with extra removal.

| Field | Value |
|---|---|
| Source | OSD `learn21.pcd`, entry 14 (zero-based) in [the input manifest](../experiments/splits.json) |
| Source SHA-256 | `11f14ec504df5ec3620187e66c8899acc9d05419cf189bf2275ccd2ab204a485` |
| Search domain | Full 640 × 480 native frame. Replace NaN components with zero. Validity is positive Z. |
| Window | Zero-based columns 198–238 and rows 167–185, both inclusive |
| Profile | Row 176 in the interactive replay and Figure 3(c). |
| Implementation | Labelled 5 × 5 L2 distance transform. The replay uses OpenCV 4.12.0 and CPU inference uses 4.11.0. Distances are approximate. |
| Predictor | Frozen UCN, seed 20260917, original validity filter at 0.8. [Gallery driver](../experiments/upstream/make_qualitative.py) |

The nearest-neighbour search must happen **before** slicing the window. Some donors lie outside the crop. Run from the repository root after installing the package and obtaining [OSD](inference.md).

```python
import sys
from pathlib import Path
import numpy as np
from proxfill import proxfill

sys.path.insert(0, str(Path("experiments").resolve()))
import pcl

raw = pcl.load("data/osd/pcd/learn21.pcd").to_array().reshape(480, 640, 3)
x = np.moveaxis(raw.copy(), -1, 0)
x[np.isnan(x)] = 0
y = proxfill(x, tau=8)
window = np.s_[167:186, 198:239]
assert (x[2][window] <= 0).sum() == 302
assert (y[2][window] <= 0).sum() == 5
np.testing.assert_array_equal(y[:, 176, 215], x[:, 179, 210])
np.testing.assert_array_equal(y[:, 176, 218], x[:, 176, 218])
```

The HTML stores derived assignments, approximate distances, rounded donor values and one depth profile. Its slider updates which original donors pass the gate. It never reruns the segmentation model or predicts scores at new radii. The [results viewer](results.html) uses the recorded runs described in the [evidence guide](evidence.md).

## README artwork

The cover uses a larger crop of the same depth frame, columns 150–469 and rows 112–400. For the illustration, we interpolated empty samples, estimated the table depth from both margins and smoothed the resulting relief. The dots and lines trace that surface. The interactive measurements above use the original full-frame search.

## Matched CPU runs for Figure 3 and Appendix D

Configure the [UCN dependencies, checkpoint and OSD paths](inference.md). Run from the repository root. The trace writes local arrays under `runs/`. It does not need OCID.

```bash
python experiments/trace_figure3.py . runs/figure3
```

The [trace](../experiments/trace_figure3.py) uses the frozen checkpoint, seed 20260917, τ = 8 and an 80% validity threshold. The two filled tensors share the same 20,425 targets and full XYZ multiset. The shuffled arm permutes only those triplets with NumPy seed 20260940. All native valid pixels stay fixed. Forward hooks check that the RGB features agree across conditions and that the normalized sum of the two streams reproduces the fused features.

| Native `learn21` input | Cosine at probes | Masks before → after | Object-F (%) |
|---|---:|---:|---:|
| Zero XYZ | 0.939 | 2 → 1 | 45.08 |
| Shuffled | 0.953 | 1 → 1 | 45.24 |
| ProxFill | 0.488 | 3 → 3 | 95.47 |

The probes at (310, 195) and (310, 300) are read after inference. Cosines use the full 64-dimensional embeddings. The embedding views show cosine similarity to the first probe. Mean shift uses the full embedding field. The zero-input prediction also contains a region near the bottom of the frame, outside the crop. Only 61.5% of that mask has positive depth, so filtering removes it.

This is a selected single-frame example. Appendix A retains the archived 45.08 and 95.45. The CPU diagnostic in Appendix D differs by 0.02 points for ProxFill. The full OSD shuffle control in Table 10 disables filtering. Keep those comparisons separate. Small floating-point differences are possible between CPU processes. Check scores and mask counts alongside activation differences.

## Edit or rebuild the figure

Extract [Figure3-TikZ.zip](Figure3-TikZ.zip). Run `xelatex en.tex` or `xelatex zh.tex` from the extracted directory. The archive includes the source plots, compact numerical fields, measurement record and provenance. To replace the fields with a fresh run, use the same directory and run the commands below.

```bash
python reduce.py /path/to/ProxFill/runs/figure3
python plots.py
xelatex -no-shell-escape en.tex
xelatex -no-shell-escape zh.tex
```

The standard paired driver is also available for a two-input check.

```bash
python experiments/run_ucn.py --dataset osd --start 14 --limit 1 --severity 0 --out runs/learn21.json
```
