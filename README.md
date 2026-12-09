# Synthetic-to-real object detection and 6D pose estimation

This private research repository extends the [GDRNPP BOP 2022 codebase](https://github.com/shanice-l/gdrnpp_bop2022) with a 33-class YOLOX-X detector, an 11-object class-aware GDRNPP pose estimator, synthetic scene generation, and RGB-D inference for tabletop manipulation. The detector covers the 21 YCB-V objects and 12 added classes. The released custom pose model covers 11 added objects, excluding peach.

The original GDRNPP implementation and its license remain in this repository. The laboratory additions are research code, not a standalone benchmark package. The full **procedure and source code** run from new-object geometry through rendering, training, RGB-D inference, and Baxter integration. The large rendered image corpora, RealSense recordings, external planner/cascade weights, and calibration correspondence records are not distributed here. The included bridge contains an empirical camera-to-base transform that must be recalibrated for a changed setup.

## Start here

1. Install Git LFS and clone with `git lfs pull`.
2. Follow the [synthetic data and new-object guide](docs/SYNTHETIC_DATA_PIPELINE.md) for assets, BlenderProc rendering, exact corpus splits, validation, and registration.
3. Follow the [training and inference guide](docs/TRAINING_AND_INFERENCE.md) for model commands and output paths.
4. Use the [model checksums](models/SHA256SUMS) to verify downloaded checkpoints.
5. For the laboratory Baxter deployment, read the [Baxter application guide](docs/BAXTER_APPLICATION.md). It distinguishes included components from the external robot, planner, and cascade software.

For scientific context, see [Diogo Martins' thesis](docs/publications/Thesis_Diogo_Martins.pdf), *Vision for AI-PackBOT: Detection and Pose Estimation of Objects for Autonomous Packing* (2026), and [Martins et al., Adding New Objects to a 6-DoF Pose Estimation Pipeline with Synthetic Data Only](docs/publications/Paper_Diogo_Martins.pdf). Both PDFs are stored in Git LFS.

## Included checkpoints

| File | Role | Training corpus | Size |
| --- | --- | --- | ---: |
| `models/detector_80k.pth` | YOLOX-X, 33 classes | `80k` detector stage | 190 MB |
| `models/detector_100k.pth` | YOLOX-X, 33 classes | `100k` detector branch | 190 MB |
| `models/detector_120k.pth` | YOLOX-X, 33 classes | `120k` detector stage | 199 MB |
| `models/pose_120k.pth` | GDRNPP, 11 added objects | `120k` pose experiment | 1.64 GB |

Weights are stored in Git LFS. A normal Git checkout without LFS leaves small pointer files, not usable checkpoints. The `80k` and `100k` checkpoints are included for comparison. The default example runs the `120k` detector and pose estimator.

## Repository map

| Path | Purpose |
| --- | --- |
| `configs/yolox/bop_pbr/` | Detector training and evaluation configurations |
| `configs/gdrn/ycbvNewPbr/` | Added-object pose training and evaluation configurations |
| `tools/object_pipeline/` | Synthetic rendering, annotation checks, and evaluation utilities |
| `scripts_data/` | Render-component wrapper, corpus inventory check, and optional lab transfer helper |
| `docs/data/synthetic_corpora_manifest.json` | Physical dataset components and logical detector/pose splits |
| `datasets/BOP_DATASETS/` | Local dataset layout and added-object meshes |
| `my_test_scene/run_bag_yolox_33_classaware_pose_hulls.py` | Offline or live RGB-D inference |
| `scripts_diogo/run_new_objects_postprocess_v5.sh` | V5 offline example |
| `scripts_baxter/` | Live deployment, grasp bridge, calibration, and Baxter ROS integration snapshots |
| `models/` | Four released checkpoints and checksums |

The repository does not include the official YCB-V image corpus or the authors' YCB-V pose weights. The combined 21 plus 11 object mode needs those separately. The included four checkpoints are sufficient for the added-object inference path once the stated meshes and environment are available. Generated 80k and 120k corpora are recorded as selections of shared components, not duplicated datasets. Their upload is deferred until an external storage destination is chosen.

## Scope and provenance

Synthetic validation sets were used for checkpoint selection and should be read as validation results, not independent final-test estimates. The independent synthetic evaluation and real recordings require separate data that are not distributed here. The original framework belongs to the GDRNPP authors. Laboratory modifications, model weights, and experiment-specific configurations are retained here to make the full procedure inspectable. Laboratory credentials, SSH keys, and current host addresses are deliberately kept outside Git.
