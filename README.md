# Synthetic-to-real 6D object pose estimation

This research repository extends the [authors' GDRNPP BOP 2022 codebase](https://github.com/shanice-l/gdrnpp_bop2022) with a 33-class YOLOX-X detector, an 11-object class-aware pose estimator, BlenderProc scene generation, RGB-D inference, and Baxter integration. The detector covers 21 YCB-V objects plus 12 added classes. The released custom pose model covers 11 added objects, excluding peach.

This is an independent research extension, **not an official GDRNPP release**. The original framework belongs to its authors. The laboratory additions are identified in [`NOTICE`](NOTICE), and [the public-release audit](docs/PUBLIC_RELEASE_AUDIT.md) records materials whose redistribution rights still need confirmation. The paper PDF is shared with the author's permission. The thesis PDF is not distributed here. Do not interpret the upstream Apache-2.0 license as a blanket license for meshes, textures, or weights.

## In action

The detection and pose examples below use different frames from the same close-view tabletop recording, with the released `120k` detector and pose estimator. Neither image includes ground-truth overlays.

**Detection:** detector-only YOLOX-X boxes for the added objects.

![Real close-view detection of added objects](docs/readme_media/real_detection_new_objects.png)

**Pose estimation:** projected hulls and object axes after V5 depth-assisted postprocessing. The on-screen rate is an instantaneous display indicator, not a sequence-level latency benchmark.

![Real close-view pose estimates for added objects](docs/readme_media/real_pose_new_objects.png)

**Robot execution:** an excerpt of a Baxter pick-and-place trial. Playback is accelerated 2.5x for the preview and does not represent a runtime measurement.

![Baxter placing an object into a box](docs/readme_media/baxter_pick_place.gif)

**Get started 🚀:** install Git LFS, clone this repository, run `git lfs pull`, and follow the [environment and asset guide](docs/TRAINING_AND_INFERENCE.md). All commands below run from the repository root in the `gdrnpp` environment. Custom object meshes and textures must be obtained separately from [BoxED_Environment](https://github.com/andrejfsantos4/BoxED_Environment) and prepared locally. Dataset images, RealSense recordings, the authors' YCB-V pose weights, and external Baxter planner/cascade weights are not bundled.

| Area | Guide |
| --- | --- |
| Detector | [Train and test](#detector) |
| Pose estimator | [Train and test](#pose-estimator) |
| Refinement module | [Experimental status](#refinement-module) |
| Synthetic renders | [Objects, settings, and corpus splits](#synthetic-renders) |
| Baxter experiments | [Deployment procedure](#baxter-experiments) |

## Detector

YOLOX-X predicts RGB boxes for all 33 classes. The released checkpoints are `models/detector_80k.pth`, `models/detector_100k.pth`, and `models/detector_120k.pth`. Training stages continue from the preceding selected checkpoint. The `90k` toothpaste run branched from `80k`, rather than leading to `100k`.

### Train

Prepare the registered BOP datasets first. The exact source scenes and train/validation selections are in the [corpus manifest](docs/data/synthetic_corpora_manifest.json). For the released later stages:

```bash
bash det/yolox/tools/train_yolox.sh \
  configs/yolox/bop_pbr/yolox_x_640_ranger_10e_ycbv33_mixed100k_toothpaste_finetune_bs32.py \
  0 train.init_checkpoint=models/detector_80k.pth

bash det/yolox/tools/train_yolox.sh \
  configs/yolox/bop_pbr/yolox_x_640_ranger_10e_ycbv33_pose120k_corpus_finetune_bs32.py \
  0 train.init_checkpoint=models/detector_100k.pth
```

The initial `50k` and `80k` configurations are under `configs/yolox/bop_pbr/`. See [training details](docs/TRAINING_AND_INFERENCE.md#6-train-or-fine-tune) for their starting weights and schedules.

### Test

The authors' YOLOX evaluation entry point accepts a config, GPU ID, and checkpoint. The configured split must exist locally:

```bash
bash det/yolox/tools/test_yolox.sh \
  configs/yolox/bop_pbr/yolox_x_640_ranger_10e_ycbv33_pose120k_corpus_finetune_bs32.py \
  0 models/detector_120k.pth
```

This tests the config's registered validation split, not an independent set by default. For real RGB-D video, use the [V5 inference command](docs/TRAINING_AND_INFERENCE.md#3-offline-rgb-d-inference).

## Pose estimator

GDRNPP uses RGB crops for the 11 added-object pose channels. The `50k`, `80k`, and `120k` pose runs were initialized independently from an ImageNet backbone. The released checkpoint is `models/pose_120k.pth`. Sensor depth assists translation during inference, not pose-network training.

### Train

Render the source components, generate `xyz_crop`, and validate the pose targets first. The released `120k` experiment uses 115,000 training images and a fixed 5,000-image validation selection:

```bash
bash core/gdrn_modeling/train_gdrn.sh \
  configs/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_11_no_peach_corpus120k_balancedval_scratch40e_bs32_pose_safe_v3.py \
  0
```

### Test

The authors' GDRNPP test entry point uses the same registered validation split:

```bash
bash core/gdrn_modeling/test_gdrn.sh \
  configs/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_11_no_peach_corpus120k_balancedval_scratch40e_bs32_pose_safe_v3.py \
  0 models/pose_120k.pth
```

Those validation images informed checkpoint selection, so their scores are not an untouched final test. For a deployed RGB-D example, see [offline and live inference](docs/TRAINING_AND_INFERENCE.md#3-offline-rgb-d-inference).

## Refinement module

The third-party RGB-D refinement module was **explored but not used in the released V5 or Baxter results**. It is separate from V5's sensor-depth translation correction. Its source is not vendored here. See the authors' [pose_refine branch](https://github.com/shanice-l/gdrnpp_bop2022/tree/pose_refine). No refinement checkpoint is released here.

### Train

Experimental preparation is under `tools/object_pipeline/setup_new12_refiner_training.py` and `tools/object_pipeline/train_new12_rgbd_refiner.sh`. These scripts were written against a locally adapted copy of the authors' refinement branch, so cloning that branch alone does not reproduce the experiment. They require a separate refinement installation, official initialization weights, and prepared data. They are not part of the supported training route.

### Test

The upstream framework provides `core/gdrn_modeling/test_gdrn_depth_refine.sh`. Evaluation requires a compatible refiner checkpoint and config, neither of which is supplied as a validated release artifact. The released results do not depend on this module.

## Synthetic renders

The [synthetic data guide](docs/SYNTHETIC_DATA_PIPELINE.md) gives the full new-object procedure: metric OBJ/PLY assets and IDs, BlenderProc 2.8.0 and Blender 4.2.1, the adapted renderer, camera intrinsics and near/far views, physics and appearance settings, BOP outputs, XYZ crops, quality gates, and validation commands. `scripts_data/render_component.sh` selects each physical render component and its dataset name. Start with a print-only check:

```bash
SYNTHETIC_DATA_ROOT=/absolute/data/volume \
  bash scripts_data/render_component.sh pilemix_v2_30k --print
```

The [manifest](docs/data/synthetic_corpora_manifest.json) distinguishes multidomain, author-style, Pilemix v1/v2, white-toothpaste, blue/red-toothpaste, and independent-evaluation components. It specifies how the `50k`, `80k`, `90k`, `100k`, and `120k` detector corpora differ from the `50k`, `80k`, and `120k` pose corpora. The large rendered datasets have **not** been uploaded. Re-render them or supply the corresponding external data before training.

## Baxter experiments

The [Baxter application guide](docs/BAXTER_APPLICATION.md) covers the verified live vision profile, atomic pose publication, camera-to-base bridge, calibration, ROS/IK handoff, grasp sequence, startup order, and safety checks. It names external planner and cascade components that this repository does not distribute. Never reuse the included empirical camera-to-base transform after moving the camera or robot. Credentials and current host addresses remain outside Git.

## Research and provenance 📚

### Cite the upstream work

The [GDRNPP authors request both citations](https://github.com/shanice-l/gdrnpp_bop2022#citing-gdrnpp) when their work is used in research:

```bibtex
@article{liu2025gdrnpp,
  title   = {GDRNPP: A Geometry-guided and Fully Learning-based Object Pose Estimator},
  author  = {Liu, Xingyu and Zhang, Ruida and Zhang, Chenyangguang and Wang, Gu and Tang, Jiwen and Li, Zhigang and Ji, Xiangyang},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)},
  year    = {2025}
}

@inproceedings{Wang_2021_GDRN,
  title     = {{GDR-Net}: Geometry-Guided Direct Regression Network for Monocular 6D Object Pose Estimation},
  author    = {Wang, Gu and Manhardt, Fabian and Tombari, Federico and Ji, Xiangyang},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month     = {June},
  year      = {2021},
  pages     = {16611--16621}
}
```

### Cite this extension

For scientific context, cite Diogo Marques Martins, *Vision for AI-PackBOT: Detection and Pose Estimation of Objects for Autonomous Packing*, Master's thesis, Instituto Superior Tecnico, and Diogo Martins et al., [*Adding New Objects to a 6-DoF Pose Estimation Pipeline with Synthetic Data Only: A Reproducible Procedure Validated on a Robot*](docs/publications/Paper_Diogo_Martins.pdf). Only the paper PDF is available here through Git LFS. The original framework and license remain attributed to the GDRNPP authors. Source and derived custom-object meshes/textures are not distributed here; obtain them from [BoxED_Environment](https://github.com/andrejfsantos4/BoxED_Environment) and follow the [asset preparation guide](docs/SYNTHETIC_DATA_PIPELINE.md#2-add-one-physical-object). Early experiments are preserved under [`dev_scripts/`](dev_scripts/README.md) but are not part of the supported run path. Validate downloaded weights with `cd models && sha256sum -c SHA256SUMS`.
