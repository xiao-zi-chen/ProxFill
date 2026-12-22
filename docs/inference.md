# Run a paired UCN experiment

The portable runner targets single-stage UCN. It loads the original network, clustering routines and evaluation code from a separate checkout. It does not require training or python-pcl. Run commands from the ProxFill root. Use a fresh output filename for each experiment.

## 1. Install

Use Python 3.11. The extended-budget archive used PyTorch 2.7.0, torchvision 0.22.0, CUDA 11.8, NumPy 2.2.6 and OpenCV 4.12.0. These commands show a Linux CUDA setup. A CPU PyTorch installation also works for testing with `PROXFILL_DEVICE=cpu`. CPU execution can be slow.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements/inference.txt
python -m pip install -e . --no-deps
git clone https://github.com/NVlabs/UnseenObjectClustering.git external/UnseenObjectClustering
git -C external/UnseenObjectClustering checkout f5a00c78f61eff70a2477ab77475c12ef821d739
```

On Windows activate with `.venv\Scripts\Activate.ps1`. The commands below are independent of shell line continuations. Use the defaults or set paths with `$env:OSD_ROOT='D:\datasets\osd'` in PowerShell and `export OSD_ROOT=/datasets/osd` in Bash.

## 2. Obtain the original inputs

| Variable | Default path from repository root | Source |
|---|---|---|
| `UCN_ROOT` | `external/UnseenObjectClustering` | [NVlabs source](https://github.com/NVlabs/UnseenObjectClustering) |
| `UCN_WEIGHTS` | `data/seg_resnet34_8s_embedding_cosine_rgbd_add_sampling_epoch_16.checkpoint.pth` | [Official checkpoint share](https://utdallas.app.box.com/s/9vt68miar920hf36egeybfflzvt8c676) |
| `OSD_ROOT` | `data/osd` | [OSD data](https://utdallas.box.com/s/latrbafzsofe36brxq9l8xaa2yrwkvkw) and [depth archive](https://utdallas.box.com/s/ncnjr4ltajku5wu7r3yhjwmp9mx9ne76), also see the [dataset collection](https://utdallas.box.com/v/uois-datasets) |
| `OCID_ROOT` | `data/OCID-dataset` | [OCID data collection](https://utdallas.box.com/v/uois-datasets) |

The portable driver checks SHA-256 before deserializing the checkpoint. The expected digest is `33c5467f317173745d3e380ab1c16232123d60e544a161e04de39c030f4f09ea`. Extract original files without re-encoding. The configured OSD directory should directly contain `image_color/learn0.png`, `annotation/learn0.png` and `pcd/learn0.pcd`. The OCID directory should contain `ARID10`, `ARID20` and `YCB10`, with `rgb`, `label` and `pcd` inside each sequence. See [the split manifest](../experiments/splits.json) for relative names and file hashes.

- OSD alone is enough for the same-collection and learn-to-test OSD checks.
- Independent-source OSD requires 120 additional ARID10 point clouds. The OCID-200 run requires these plus the RGB, PCD and labels for all 200 held-out targets. Only invalidity masks from ARID10 contribute to that bank.
- The 1,570-image robustness sweep uses the complete held-out collection and the ordering in [ocid_path_index.json](../evidence/original/results/ocid_path_index.json). This larger split has names but no per-file digests beyond the checked subset.
- OSD labels are remapped to consecutive IDs. OCID removes label 1, and label 2 in tabletop sequences, before remapping. Newly removed locations must previously have positive Z. Preserve existing X/Y at native zero depth outside the intervention.

## 3. Start small

```bash
python experiments/run_ucn.py --dataset osd --limit 1 --severity 0 --out runs/one.json
```

The runner reads all bank-source masks before constraining the target subset. Regardless of the selected target count, it reports the achieved removal rate, saves filter-on and filter-off metrics, and records the runtime, input ordering and code hashes. Partial files are saved after the first frame and every 10 frames. Resume a matching partial file by repeating the same command with `--resume`. For a different device, create a new output and use `--start 80` to begin at the 81st target. Keep device-specific results separate.

## 4. Reproduce the independent-source comparison

First validate the generator without loading torch or UCN. Each target uses the same original index as the paper. The extended budget additionally checks the packed mask SHA-256 for every frame.

```bash
python experiments/run_ucn.py --dataset osd --source arid10 --severity 0.2 --tries 120 --masks-only --out runs/osd-masks.json
python experiments/run_ucn.py --dataset ocid200 --source arid10 --severity 0.2 --tries 120 --masks-only --out runs/ocid-masks.json
```

Then run Table 39 and compare to the per-frame reference.

```bash
python experiments/run_ucn.py --dataset osd --source arid10 --severity 0.2 --tries 120 --out runs/osd.json
python experiments/run_ucn.py --dataset ocid200 --source arid10 --severity 0.2 --tries 120 --out runs/ocid.json
python experiments/compare.py runs/osd.json runs/ocid.json
```

| Target | Mean removal | Original Object-F / Boundary-F | ProxFill Object-F / Boundary-F |
|---|---:|---:|---:|
| OSD 111 | 20.0242% | 82.29 / 60.23 | 88.76 / 73.44 |
| OCID 200 | 20.0180% | 88.16 / 73.10 | 90.55 / 80.15 |

Only the archived reference is fixed. Changes in PyTorch, device reductions and clustering can affect inference. Inspect paired changes and the reported exact-match count. For a strict same-machine check add `--exact`. A subset requires explicit `--allow-subset`.

## 5. Other protocols

The generator uses a 30×40 placement prior. It harvests 8-connected components of at least four pixels and excludes bounding boxes larger than one quarter of a frame. It mirrors shapes with probability 0.5. Sampling uses `20260831 + original_frame_index`. The attempt cap equals `tries × number_of_eligible_shapes`. Complete shapes can overshoot the target. Source exclusion removes the current frame's shapes when other shapes are available. A same-collection placement prior still sees the entire unlabeled collection.

| Trial | Command arguments to append to `python experiments/run_ucn.py` | Interpretation |
|---|---|---|
| Table 5, OSD | `--dataset osd --severity 0 .05 .1 .2 --variants zeros nearest_all proxfill --out runs/grid-osd.json` | Macro averages only the three nonzero levels |
| Table 5, OCID | `--dataset ocid1570 --severity 0 .05 .1 .2 --variants zeros nearest_all proxfill --out runs/grid-ocid.json` | Separate bank built on the held-out collection |
| Tables 6A and 22 | `--dataset osd --variants zeros proxfill nearest_all nearest_ray telea_all telea_gate rgb_guided_gate --out runs/local17.json` | Repeat with seeds 20260918 and 20260919 and unique names |
| Table 23, OCID | `--dataset ocid200 --source arid10 --tries 12 --out runs/transfer17.json` | Three seeds. The original cap achieves 13.91% mean removal |
| Table 23, OSD | `--dataset osd --source arid10 --tries 12 --out runs/transfer-osd.json` | One seed. The original cap achieves 9.70% |
| File-disjoint OSD | `--dataset osd --source osd-learn --out runs/osd-test.json` | 45 source and 66 test frames |

The default inference seed is 20260917. The original depth filter tests each predicted instance against its own input variant at 0.8 on OSD and 0.5 on OCID. Both flags reuse the same raw segmentation. Scores inside each result row are fractions. The overall summary is in percent. Table 6B holds prediction or support references fixed, a different comparison available as archived crossed scores.

## 6. Transparent objects

Use the [four original D435 pairs](https://github.com/Shreeyak/cleargrasp/tree/0688647e49380139e440bacbe8562132bb2afbd7/data/sample_dataset/real-val/d435) and the 120 source PCD files. This script verifies all input hashes before decoding EXRs. It uses the original camera intrinsics and never uses object masks to place holes.

```bash
python experiments/cleargrasp.py external/cleargrasp/data/sample_dataset/real-val/d435
```

This comparison measures material dependence and depth discrepancy. In four pairs, observed and generated whole-frame losses average 14.19% and 14.20%, while object-interior losses average 49.98% and 4.34%.
