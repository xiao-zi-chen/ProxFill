# Evidence by table

The table numbers follow the [arXiv paper](https://arxiv.org/abs/2612.37311). The original audit predates several additions, so some comments in archived scripts refer to earlier numbering. Use the table labels and filenames below to locate a result.

## How to read the audit

`python reproduce.py` runs locally. It verifies [the input manifest](../evidence/sha256.json) before and after the checks. This detects accidental changes relative to the checked-out manifest. All checks operate on released records and require no network requests.

1. [Original audit](../evidence/original/audit_paper_numbers.py) compares 281 assertions with the corresponding summaries or records. The four generators under `evidence/original/scripts` also rebuild 12 tables and three section fragments. Their targets are the historical LaTeX files in `paper_tables`. Some captions and terminology have since changed.
2. [Extended audit](../evidence/check_tables.py) aggregates the supplied frame scores, confusion matrices, diagnostic records, scan sums and histograms. [paper_cells.json](../evidence/paper_cells.json) contains the printed decimal targets by table, numeric row and numeric column. An error exceeding half a unit of the last printed digit fails the check. Table 4 uses displayed differences. Table 5 averages its three nonzero levels.
3. [Explorer](../evidence/explore.py) exports the paired comparisons and checks the plotted endpoints of Figure 4. The plot's two UCN runs differ from the Table 5 runs. Its OCID panel uses 400 held-out frames, while Table 5 uses all 1,570.

The two numerical audits overlap. They do not establish that every model was rerun, that all underlying annotations are correct or that every prose claim has been tested. Boundary-F in the archives comes from prediction evaluation. The intersection-only utility in `proxfill.metrics` cannot recover it.

## Find the records

Paths below are relative to `evidence/`. Prefixes O, C and S stand for `original/results/`, `controls/` and `sensors/`. Entries give the most direct starting point for each comparison.

| Table | Measurement | Input records | Check |
|---|---|---|---|
| 1–3 | Depth inpainting, component statistics and failure at low removal | O `inpaint_ablation_*`, `corruption_validation_*`, `ucn_protocol_*` | Original audit |
| 4 | Clean comparison, two backbones and two crop variants | O `final_board_osd111`, `msm_protocol_osd111` and `original/baselines/` | Archived references and 60 paired cells |
| 5 | OSD-111 and OCID-1570 robustness | O `grid_osd111`, `grid_ocid_heldout` | 60 cells from the paired grids |
| 6 | Filter on/off and fixed support | C `classical_osd111_seed*`, `reference_*` | 32 cells. Predictions and support vary independently in panel B |
| 7–9 | Image bootstrap, repeatability and sentinel placement | O `bootstrap_*`, `repeat_*`, `sentinel_nofilter_osd111` | Archived intervals, repeat table and placement checks |
| 10–13 | Matched fills, MSMFormer, UOIS-Net-3D and HouseCat6D pilot | O `matched_*`, `msm_protocol_*`, `uois_*`, `housecat_pilot*` | Historical table generators. The matched, UOIS and HouseCat checks cover 252, 168 and 1,008 means |
| 14–15 | A800 stage sums and object-interior stratification | O `efficiency`, `object_invalid*`, `stratify_clean` | Timing generator and archived stratification |
| 16–17 | Threshold selection and later sweep | O `gated_ocid_ARID10`, `tau_sweep_*` | Two generated tables. Do not reselect on the diagnostic grid |
| 18–21 | Learned methods, component utility, calibration | O `qaf_eval_uoais_fit`, `made_eval_*`, `hole_*`, `corruption_validation_*` | Four generated tables |
| 22–24 | Seven local rules, independent source, spatial missingness | C `classical_osd111_seed*`, `arid10_to_*` | Three-seed OSD, one-seed OSD transfer and three-seed canonical OCID comparisons |
| 25–26 | HouseCat6D at two resolutions | C `housecat100_*`, `housecat_local` | Five scenes, 100 common frames, anchors and signed differences |
| 27 | Paired OCID confidence intervals | O `grid_ocid_heldout`, `ocid_path_index` and C `arid10_to_ocid200_canonical*` | 20,000 bootstrap draws, RNG 20261111. Merge top/bottom views into 50 directory groups |
| 28–30 | Measured pipelines, geometry and nested removal | C `factorial_timing`, `geometry.csv` and S `osd111_sequential` | 240 timings, 111 geometry frames and 111 cumulative-removal frames |
| 31–33 | HomebrewedDB Kinect-v2 | S `calibration_*` and `tof_*` | 52 frames, 13 scenes, five inference seeds. Seeds reuse frames |
| 34–35 | Ouster OS2-128 | S `lidar74`, `lidar_quantiles.npz` and `locality` | Compare filled-only and all-withheld support. The first 50 scans are contained in the 74-scan run |
| 36 | SemanticKITTI with frozen SalsaNext | S `semantickitti` | Sum 50 confusion matrices per condition. Ground-truth column 0 is ignored for 19-class mIoU |
| 37–38 | Calibration-scaled gate and inverse-depth control | S `calibration_*`, `tof_*` | Same 52 frames across five seeds, filter on/off. Inverse depth is a derived control |
| 39 | Matched severity, independent ARID10 source | C `matched20_osd` and `matched20_ocid` | 311 original target rows. [Raw-data runner](inference.md) verifies every mask hash |
| 40 | ClearGrasp | C `transparent_inputs` and `verified_material_pairs` | Four D435 pairs. [Raw-data check](inference.md#6-transparent-objects) includes geometry and unchanged uncovered pixels |

## Units and limitations

- Archived segmentation rates are fractions. Reported scores are percentages, with changes in percentage points. Average frames equally unless the table explicitly specifies a different estimand. For the three-seed cluster intervals, average seeds within frame before grouping.
- The label-aware region analysis never supplies masks to the corruption generator. The separate file-disjoint OSD trial uses 45 learn frames to corrupt 66 test frames. Filenames alone do not establish scene independence.
- The extended runs request 20% of previously valid returns. The original and extended caps are 12 and 120 attempts per eligible shape. The material check can extend to 1,200. Under the original same-collection setting, the prior uses target masks of invalidity.
- The sensor archive keeps per-frame or per-scan sufficient statistics. LiDAR mean and RMSE use pooled sums. Quantiles use counts at one-micrometre spacing up to 2 m, with larger values in an overflow bin. Both reported quantiles fall below the overflow bin. It would be incorrect to average scan medians.
- The original results include both per-image and aggregate-only records. Reformatting a summary cannot recover missing predictions. External models, raw sensor logs, personal machine paths and private review material are excluded.
