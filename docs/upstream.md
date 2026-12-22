# Other backbones and ablations

The [portable UCN guide](inference.md) is the starting point. This directory documents the authors' additional drivers for external research repositories. The default CPU audit does not depend on any of these projects. A driver in this section means that code and archived results are provided. It does not mean that a particular third-party environment has been rebuilt or validated on the reader's hardware.

Use one environment per upstream model. Follow that project's installation requirements, including compiled operators. Install this repository there with `python -m pip install -e . --no-deps` if the environment already provides NumPy and OpenCV. Keep upstream source and weights outside version control. Use trusted checkpoints and record their hashes with your run.

### UCN and crop refinement

Set `UCN_ROOT` and `UCN_WEIGHTS` as in the [inference guide](inference.md). Run from the repository root. The upstream NVIDIA project also imports its training and visualization utilities, which can require additional dependencies. The compatibility helper in `experiments/upstream/locations.py` loads the shipped YAML tuple tags and restores scalar aliases needed by older code.

The Table 4 driver expects both `seg_resnet34_8s_embedding_cosine_rgbd_add_sampling_epoch_16.checkpoint.pth` and `seg_resnet34_8s_embedding_cosine_rgbd_add_crop_sampling_epoch_16.checkpoint.pth` in the same directory. Crop refinement clusters the second-stage features and maps the results back to the full image. On a Linux CUDA installation, use the following examples.

```bash
mkdir -p runs
python experiments/upstream/eval_ucn_leaderboard.py --dataset osd --dataset-root data/osd --output runs/board.json
python experiments/upstream/eval_gated_fill.py --dataset ocid --dataset-root data/OCID-dataset --scene-filter ARID10 --count 120 --taus 0 2 4 8 16 1e9 --severities 0 .2 --output runs/select.json
python experiments/upstream/eval_gated_fill.py --dataset ocid --dataset-root data/OCID-dataset --scene-filter held_out --count 400 --taus 0 8 --severities 0 .05 .1 .2 --output runs/sweep400.json
python experiments/upstream/eval_ucn_protocol.py --dataset osd --dataset-root data/osd --severities .005 .02 .05 .1 .25 --output runs/protocol.json
```

The first grid is for selection. The separate 400-frame sweep supplies panel (b) of Figure 4. The full 1,570-frame grid is in Table 5. Unconditional filling uses `1e9` in the historical drivers. The public function also accepts `np.inf`.

### MSMFormer and MSMFormer+

Use the [MSMFormer checkout](https://github.com/IRVLUTD/UnseenObjectsWithMeanShift), revision `d1c848758df84a7df0dd889bfd50ffd91747a028`, and follow the upstream instructions for Detectron2 and deformable attention. Place the TableTop [RGB-D weights](https://utdallas.box.com/s/e93nx0gj3x38so4o3zj3p9fzo3pvwqgy) and associated configs in your own data directory. Set `MSM_ROOT` to this checkout. Use the upstream RGB-D additive-fusion evaluation configuration, matching the OSD loader settings. The driver uses confidence 0.7 and a low threshold of 0.4.

```bash
export MSMFORMER_BACKBONE_MODE=RGBD
export MSM_ROOT="$PWD/external/UnseenObjectsWithMeanShift"
python experiments/upstream/eval_msmformer_depthfill.py --dataset osd --dataset-root data/osd --legacy-cfg "$MSM_ROOT/experiments/cfgs/seg_resnet34_8s_embedding_cosine_rgbd_add_tabletop.yml" --model-cfg "$MSM_ROOT/MSMFormer/configs/mixture_UCN.yaml" --crop-cfg "$MSM_ROOT/MSMFormer/configs/crop_mixture_UCN.yaml" --weights data/msm/norm_RGBD_pretrained.pth --crop-weights data/msm/crop_RGBD_pretrained.pth --input-image RGBD_ADD --taus 0 8 1e9 --severities 0 .1 .2 --output runs/msm.json
```

The `data/msm` paths describe external files. This example uses the upstream TableTop YAML. The exact historical server YAML is not bundled. Check the upstream configuration, image normalization and dataset order before comparing with the archive.

### Additional implementations

| Driver in `experiments/upstream/` | Scope and required assets |
|---|---|
| `eval_matched_fill_controls.py` | Table 10. Run `--self-test` without weights. For OSD use `--dataset osd --dataset-root data/osd --count 111 --repeat 1 --output runs/locality.json`. Repeat indices 2 and 3 need distinct outputs. |
| `eval_sentinel_geometry.py` | Spatial coordinates and shuffled donors with a fixed invalid mask. Requires UCN weights. |
| `eval_dafusion_inpaint_ablation.py` | Requires a compatible DA-Fusion source tree, training configuration, registered datasets and external weights. The archived score check works independently. |
| `eval_uois3d_proxfill.py` | Table 12. Install [UOIS](https://github.com/chrisdxie/uois), set `UOIS_ROOT` and supply the depth-seeding TOD and region-refinement OID checkpoints via `--weights-root`. Hashes are in [the original receipt](../evidence/original/results/uois_official_weights_receipt.json). |
| `eval_housecat6d_proxfill.py` | Table 13 pilot. Use `--root data/housecat6d_test --selection experiments/upstream/housecat100.json --resolution vga --output runs/housecat-vga.json`. Use `native` for the second resolution. The manifest fixes 20 frames in each of five scenes. |
| `train_made.py` and `eval_made.py` | Learned front-end diagnostic. Fit on ARID10 using `--dataset-root data/OCID-dataset --out runs/made_arid10.pth`. Evaluate with `--dataset ocid --dataset-root data/OCID-dataset --scene-filter held_out --count 150 --output runs/made-heldout.json`. |
| `build_hole_utility.py`, `train_hole_gate.py` and `eval_hole_oracle.py` | Component-level utility, fitted classifier and GT-assisted diagnostic. The classifier additionally requires scikit-learn. An oracle requires labels and cannot be deployed as an inference rule. |
| `measure_efficiency.py` and `measure_object_invalid.py` | Stage timing and missingness diagnostics. Keep device and synchronization details with the reported numbers. |
| `make_qualitative.py` | Re-render selected examples in the upstream UCN environment. The published figure illustrates large differences and is not a random sample. |

Some scripts use their upstream project's CUDA and library conventions. The additional sensor studies include archived sufficient statistics for tabulation. They do not include an end-to-end installation or raw runner for every external sensor or baseline.
