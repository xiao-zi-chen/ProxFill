<div align="center">

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/assets/banner-mobile-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/assets/banner-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img src="docs/assets/banner.svg" width="100%" alt="ProxFill · Invalid Depth Is Not Missing Depth · ICLR 2027">
</picture>

<strong><a href="https://openreview.net/profile?id=~Yucheng_Xiao2">Yucheng Xiao</a><sup>1,3</sup> · <a href="https://openreview.net/profile?id=~Tinghe_Zhang3">Tinghe Zhang</a><sup>1,2</sup> · <a href="https://openreview.net/profile?id=~Haojia_Xiang2">Haojia Xiang</a><sup>3</sup> · <a href="https://openreview.net/profile?id=~Shilei_Chen1">Shilei Chen</a><sup>3</sup> · <a href="https://openreview.net/profile?id=~Jiaxing_Li9">Jiaxing Li</a><sup>1,3</sup> · <a href="https://openreview.net/profile?id=~Jiaheng_Chen2">Jiaheng Chen</a><sup>1,3*</sup></strong>

<sup>1</sup>Northeastern University, China　<sup>2</sup>Institute of Automation, Chinese Academy of Sciences　<sup>3</sup>Harbin Institute of Technology, Shenzhen

<sup>*</sup> Corresponding author · Jiaheng Chen

[**arXiv:2612.37311**](https://arxiv.org/abs/2612.37311)　·　[**PDF**](https://arxiv.org/pdf/2612.37311)　·　[**OpenReview**](https://openreview.net/forum?id=VBuqRJIIHa)　·　[**Interactive demo ↓**](https://github.com/xiao-zi-chen/ProxFill/raw/refs/heads/main/docs/index.html)　·　[**Results viewer ↓**](https://github.com/xiao-zi-chen/ProxFill/raw/refs/heads/main/docs/results.html)　·　[**中文**](docs/README.zh-CN.md)

[Quick start](#quick-start)　/　[Evidence](#what-changes)　/　[Reproduction](#reproduce-the-results)　/　[Limitations](#when-to-be-careful)　/　[Citation](#citation)

</div>

**What does a segmentation model see when a depth camera returns nothing?** Some RGB-D loaders write missing points at the camera origin. ProxFill copies a nearby valid XYZ triplet into a missing pixel only if the donor falls within a pixel radius. It leaves measured points untouched. The operation needs no RGB, training or new model parameters.

<img src="docs/assets/example.png" width="100%" alt="Three OSD frames. RGB, missing depth highlighted in orange, ground truth, original UCN segmentation and ProxFill. The last column separates objects that the baseline merged.">

*Figure 1. Three selected OSD frames with 10% requested removal. Both columns of predictions use the same UCN weights. For all 111 native frames, see [Table 4](#what-changes).*

## Quick start

Clone once. Python 3.10+ runs the input operation on CPU. The only runtime dependencies are NumPy and OpenCV.

```bash
git clone https://github.com/xiao-zi-chen/ProxFill.git
cd ProxFill
python -m pip install -e .
python examples/quickstart.py
```

```python
import numpy as np
from proxfill import proxfill

xyz = np.zeros((3, 1, 7), dtype=np.float32)
xyz[:, 0, 0] = [-0.6, 0.2, 1.0]
xyz[:, 0, 6] = [ 0.9, 0.4, 2.0]
out = proxfill(xyz, tau=2)
print(out[2, 0])  # [1. 1. 1. 0. 2. 2. 2.]
```

For an organized cloud on disk, the CLI preserves dtype and layout and refuses to overwrite existing files. The optional mask marks only newly copied points.

```bash
python -m proxfill input.npy filled.npy --layout HWC --tau 8 --mask copied.npy
```

| Setting | Contract |
|:--|:--|
| Input | Finite XYZ of shape `(3, H, W)` for the Python API. CLI defaults to `CHW` and also accepts `HWC`. Convert sensor invalids according to your loader first. |
| Validity | A return has `Z > 0`. Keep the original validity mask if later stages need measured support. |
| Distance | OpenCV labelled 5×5 L2 approximation in pixels. Ties follow OpenCV. `tau=0` disables filling. `tau=np.inf` permits any original donor. |
| Output | A new array. All measured values and out-of-gate entries stay unchanged. Copies never become donors. An all-invalid cloud passes through unchanged. |

## See one decision

Download [the demo](https://github.com/xiao-zi-chen/ProxFill/raw/refs/heads/main/docs/index.html) and open it in a browser, or open `docs/index.html` from your clone. Select **p** and **r**, then change the radius. At 8 px, the first point receives an XYZ triplet from three rows away. The other stays missing. The 13 selectable radii replay the full-frame search on the same 41 × 19 window shown here.

<img src="docs/assets/method.png" width="100%" alt="Frozen UCN with two XYZ inputs on the same native OSD frame. In a 41 by 19 window, a 5.79 pixel lookup copies a full vector and an 8.59 pixel lookup leaves the original value.">

*Figure 3. Zero encoding gives one mask and local copying gives three in this selected example. The input image, checkpoint, clustering seed and 80% validity threshold are shared. The separate shuffle diagnostic is in Appendix D.*

[Reproduce the three runs](docs/demo.md) · [Editable figure and plotting data](docs/Figure3-TikZ.zip) · [Input operation](src/proxfill/core.py)

## What changes

Each row compares two inputs to the same frozen pipeline. Scores are percentages, changes are percentage points. A plus sign in a model name denotes crop refinement.

**Table 4 · Native OSD, 111 frames, original filter on**

| Pipeline | Object-F → ProxFill | Δ | Boundary-F → ProxFill | Δ |
|:--|--:|--:|--:|--:|
| UCN | 86.26 → 89.03 | +2.77 | 67.38 → 74.44 | +7.06 |
| UCN+ | 87.28 → 90.05 | +2.77 | 70.50 → 77.43 | +6.93 |
| MSMFormer | 82.81 → 88.85 | +6.04 | 60.61 → 75.72 | +15.11 |
| MSMFormer+ | 86.50 → 89.01 | +2.51 | 68.30 → 76.21 | +7.91 |

**Table 39 · Independent corruption source, frozen UCN, original filter on**

Both the shape bank and the location prior use 120 ARID10 development frames. Placement continues until each target reaches its integer removal budget. Values are equal-frame means from one paired inference seed.

| Target | Valid pixels removed | Object-F → ProxFill | Boundary-F → ProxFill |
|:--|--:|--:|--:|
| OSD · 111 frames | 20.02% | 82.29 → 88.76 | 60.23 → 73.44 |
| OCID · 200 held-out frames | 20.02% | 88.16 → 90.55 | 73.10 → 80.15 |

**Why locality matters.** Keeping the filled pixels and the multiset of complete XYZ vectors fixed, local assignment gives 88.51 Object-F versus 54.60 after shuffling (Table 10, OSD, 20% requested, filter off). In a separate matched experiment with filtering on, RGB-guided filling scores 88.98 and ProxFill 88.57 (Table 22). Several local treatments help the frozen model.

## Reproduce the results

| Goal | Start here | Requires |
|:--|:--|:--|
| Inspect a particular gain or loss | [Download the paired viewer](https://github.com/xiao-zi-chen/ProxFill/raw/refs/heads/main/docs/results.html) or open `docs/results.html` | A browser |
| Rebuild reported numbers | [Table-to-file map](docs/evidence.md) and `python reproduce.py` | NumPy |
| Run one frame or a full UCN split | [Inference guide](docs/inference.md) | Upstream UCN, checkpoint and raw data |
| Compare other models and controls | [Upstream drivers](docs/upstream.md) | Each upstream environment |

From a clone, the following check works offline once NumPy is installed.

```bash
python reproduce.py
```

It verifies 131 input hashes, runs the original 281-value audit, rebuilds 15 historical LaTeX files, and checks 640 printed cells in 22 extended-paper tables. The audits overlap. Both use stored records. New model inference is a separate step.

- `runs/explorer.html` and `runs/paired.csv` contain **7,346 paired rows** for Tables 5 and 39. Sort by largest losses to inspect failures.
- `runs/cells.csv` compares reported and recomputed scores at the precision of each entry.
- `runs/figure4.csv` covers the figure's three panels. The OCID curve uses a separate 400-frame run. Table 5 uses 1,570 frames.
- `evidence/original/regenerated_tables/` contains the historical table and section sources.

For tests, including fixed-mask controls and the CLI, run the following commands from the repository root.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python experiments/upstream/eval_matched_fill_controls.py --self-test
```

## When to be careful

- **Scale and occlusion.** A donor across an object edge can belong to a different surface. On HouseCat6D at VGA, Boundary-F fell from 24.29 to 18.94 with an 8 px gate. Scaling to 4.59 px recovered 22.25. The reference radius was selected on 120 ARID10 frames.
- **Measurement and segmentation.** A copied point may lie off the target ray. Full UOIS-Net-3D lost 0.85 Object-F on native OSD. A separate SalsaNext range-image experiment lost mIoU. Check the downstream consumer.
- **Materials.** The empirical generator resamples observed shapes and locations. Matching the frame-wide loss rate in four ClearGrasp pairs produced 4.34% loss on transparent objects, compared with 49.98% measured. Table 5 uses unlabeled target statistics. Table 39 excludes them.
- **Timing.** A 25.5% reduction in an A800 stage sum included removing the validity filter. A separate server measured 189.77 versus 189.54 ms with an interval for the difference spanning zero. Timing depends on which stages run.

## Citation

```bibtex
@inproceedings{xiao2027invalid,
  title         = {Invalid Depth Is Not Missing Depth},
  author        = {Xiao, Yucheng and Zhang, Tinghe and Xiang, Haojia and
                   Chen, Shilei and Li, Jiaxing and Chen, Jiaheng},
  booktitle     = {The Fifteenth International Conference on Learning Representations},
  year          = {2027},
  eprint        = {2612.37311},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.37311}
}
```

[Paper and code metadata](CITATION.cff) · [Data, software and terms](NOTICE.md) · [Contributing](CONTRIBUTING.md)

We thank the authors of [UCN](https://github.com/NVlabs/UnseenObjectClustering), [MSMFormer](https://github.com/IRVLUTD/UnseenObjectsWithMeanShift) and the benchmark datasets. Obtain models and data directly from their authors.
