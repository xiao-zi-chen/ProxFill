# Software and data provenance

The authors have not specified a redistribution license for the project code. No third-party code, model, photograph or dataset is relicensed by this repository. Confirm permission with the authors before redistributing material.

The ProxFill algorithm, the selected experimental drivers and the numerical records are supplied for inspection alongside [*Invalid Depth Is Not Missing Depth*](https://arxiv.org/abs/2612.37311). The gallery in the README reproduces the authors' OSD figure. The image and underlying dataset retain their original terms. Machine paths in the archived records have been removed or replaced with relative identifiers. No benchmark archives or model weights are bundled.

Figure 3 and the interactive replay use the same native OSD frame as the first row of the Appendix A gallery. The README artwork uses a smoothed relief derived from the same depth frame. Its dots and lines are illustrative. The experimental measurements appear in the paper and interactive replay. See the [derived sample notes](docs/demo.md). The [OpenReview paper record](https://openreview.net/forum?id=VBuqRJIIHa) lists CC BY 4.0 for the paper. That record does not grant a software or dataset license.

External dependencies retain their respective terms. Obtain all source code and weights from the original authors.

| Resource | Role |
| --- | --- |
| [NVlabs UCN](https://github.com/NVlabs/UnseenObjectClustering/tree/f5a00c78f61eff70a2477ab77475c12ef821d739) | Predictor, clustering, evaluator and crop refinement. See the [NVIDIA license](https://github.com/NVlabs/UnseenObjectClustering/blob/f5a00c78f61eff70a2477ab77475c12ef821d739/LICENSE.md). |
| [MSMFormer](https://github.com/IRVLUTD/UnseenObjectsWithMeanShift/tree/d1c848758df84a7df0dd889bfd50ffd91747a028) | Alternative predictor and crop refinement |
| [UOIS-Net-3D](https://github.com/chrisdxie/uois) | Depth-seeding and region refinement |
| [ClearGrasp](https://github.com/Shreeyak/cleargrasp/tree/0688647e49380139e440bacbe8562132bb2afbd7/data/sample_dataset/real-val/d435) | Four original real-validation pairs used in the material check |
| [HouseCat6D](https://sites.google.com/view/housecat6d) and [HomebrewedDB](https://bop.felk.cvut.cz/datasets/) | Resolution and time-of-flight controls |
| [SemanticKITTI](https://www.semantic-kitti.org/) and [SalsaNext](https://github.com/TiagoCortinhal/SalsaNext) | Outdoor semantic segmentation comparison |

Only load trusted upstream models. The portable UCN driver verifies a fixed SHA-256 digest and requests tensor-only deserialization before strict state loading. Third-party environments may use their own loading conventions.
