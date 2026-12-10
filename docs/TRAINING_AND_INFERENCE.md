# Training and inference

Run commands from the repository root. This guide distinguishes what can run with the released checkpoints from what requires the original training corpora. The four checkpoints are in Git LFS. Raw rendered images, BOP YCB-V assets, rosbags, and robot calibration are not distributed here.

## 1. Environment and weights

Use Linux, an NVIDIA GPU with a compatible driver, Miniconda, and Git LFS. The installation helper targets Python 3.9, PyTorch 1.13.1 with CUDA 11.6, MMCV 1.7.2, and the pinned Detectron2 revision. CUDA extensions compile locally, so the NVIDIA driver and CUDA toolchain must match the host.

```bash
git lfs install
git clone https://github.com/flashbanggreg-eng/gdrnpp-bop2022-lab-private.git
cd gdrnpp-bop2022-lab-private
git lfs pull
bash scripts_diogo/install_inference_environment.sh gdrnpp
conda activate gdrnpp
cd models && sha256sum -c SHA256SUMS && cd ..
```

The installation helper needs network access, a working CUDA development environment, and OpenGL/EGL development libraries for the native renderer. It compiles the FPS and EGL extensions in this clone. The original framework's `scripts/install_deps.sh` and `requirements/requirements.txt` contain its broader training dependencies. Verify the environment with a small inference run before launching a long training job.

## 2. Required assets

For inference on the 11 added objects, prepare the metric pose meshes locally under `datasets/BOP_DATASETS/ycbv_orange_centered/models/`, `ycbv_extra_objects/models/`, and `ycbv_fruit_objects/models/`. Matching textured assets for rendering belong under `ycbv_extra_objects_textured/models/`, `ycbv_fruit_objects_textured/models/`, and `ycb_custom_centered/models/`. These meshes and textures are **not distributed in this repository**. Obtain the source assets from [BoxED_Environment](https://github.com/andrejfsantos4/BoxED_Environment) and follow the [asset preparation guide](SYNTHETIC_DATA_PIPELINE.md#2-add-one-physical-object). Object IDs are `22` through `30`, then `32` and `33` for the custom pose model. ID `31` is peach and is not in this pose checkpoint.

For training, obtain the official YCB-V BOP dataset and place its models and images under `datasets/BOP_DATASETS/ycbv/` following the GDRNPP layout. Render the custom scenes before starting either trainer. Dataset registrations live in `tools/object_pipeline/`, and the active split names appear in each configuration. The pose trainer also requires precomputed `xyz_crop` targets, generated from the BOP scene annotations and metric meshes. Inspect the render and XYZ validation reports before training. The public [BlenderProc BOP example](https://github.com/DLR-RM/BlenderProc/blob/v2.8.0/examples/datasets/bop_challenge/main_ycbv_random.py) is a starting point, not a drop-in generator for this 33-object corpus.

For the original 21 YCB-V poses in combined inference, obtain the authors' YCB-V GDRNPP checkpoint and the official YCB-V meshes separately. These four released weights alone cover detection for all 33 classes and pose estimation for the 11 listed additions, not YCB-V pose estimation.

## 3. Offline RGB-D inference

The V5 launcher uses the `120k` detector and `120k` custom pose estimator by default. It reads a RealSense `.bag`, writes an annotated MP4, and writes framewise JSON results. Use the original recording resolution through `WIDTH` and `HEIGHT` when it differs from the defaults (`1280` by `720`). YOLOX internally prepares its own `640` by `640` input.

```bash
PYTHON=python bash scripts_diogo/run_new_objects_postprocess_v5.sh \
  /path/to/recording.bag output/v5_120k.mp4 output/v5_120k.json
```

To compare the released detectors with the same pose weights, select a checkpoint explicitly:

```bash
YOLO_CKPT=models/detector_80k.pth PYTHON=python \
  bash scripts_diogo/run_new_objects_postprocess_v5.sh \
  /path/to/recording.bag output/v5_80k.mp4 output/v5_80k.json
```

Replace `detector_80k.pth` with `detector_100k.pth` for that branch. Keep the pose checkpoint fixed when comparing detectors. `--new-objects-only` skips the unavailable official YCB-V pose network, although YOLOX still uses its full 33-class vocabulary. The V5 processing includes sensor-depth translation, geometric checks, and temporal tracking. Its JSON and projected hulls are not raw network outputs.

## 4. Live RealSense inference

Connect a supported RealSense camera, then run:

```bash
PYTHON=python bash scripts_diogo/run_new_objects_postprocess_v5.sh --live
```

Live mode requests `640` by `480` RGB-D frames at a nominal `30` frames per second, processes the newest delivered frames, disables video encoding, and runs headless. Acquisition rate is not pose-update rate. The optional JSON argument is a **final report written when the process exits**, not a per-frame live state feed:

```bash
PYTHON=python bash scripts_diogo/run_new_objects_postprocess_v5.sh \
  --live output/live_session_results.json
```

Stop the process cleanly to allow its final report to be written. This general V5 launcher does not publish the per-frame state expected by the robot bridge.

For the distinct Baxter deployment profile, see [Baxter application](BAXTER_APPLICATION.md). Its verified filtered vision variant publishes an atomic per-update pose file for the robot bridge, unlike the final-report JSON described in this section.

## 5. Generate and validate training data

The [synthetic data and new-object guide](SYNTHETIC_DATA_PIPELINE.md) is the authoritative walkthrough for object assets, BlenderProc 2.8.0, the included adapted renderer, exact dataset names, and the detector/pose split distinction. The [manifest](data/synthetic_corpora_manifest.json) records the source components and counts. Use `scripts_data/render_component.sh` to set the experiment-specific dataset name and output directory, then run the checks below. The 5k pose validation set was kept separate from gradient updates but was used for checkpoint selection.

The core preparation steps are:

```bash
python tools/object_pipeline/render_ycbv33_multidomain_physics.py --help
python tools/object_pipeline/generate_extra_xyz_crop_offline.py --help
python tools/object_pipeline/validate_bop_xyz_crops.py --help
python scripts_data/check_synthetic_corpora.py --manifest-only
```

Rendering a new corpus requires supplying the official YCB-V assets and a writable data volume. Validate RGB, depth, camera matrices, boxes, visible masks, and pose/XYZ alignment before training. The large source corpora are not currently published, so the training commands below require either a fresh render or a separately supplied dataset. Reusing the checkpoint names without reconstructing the corresponding datasets does not reproduce the original experiment.

## 6. Train or fine-tune

YOLOX-X uses 33 global classes. The `50k` detector starts from generic pretrained detector weights. The `80k` detector continues from the selected `50k` detector. The `90k` and `100k` branches both start from the selected `80k` detector, and `120k` continues from the selected `100k` detector. The released `80k` checkpoint lets a reader start the `100k` branch without retraining the earlier stages. The `100k` checkpoint similarly initializes the `120k` stage. Run the following only after the named datasets have been generated and registered:

```bash
bash det/yolox/tools/train_yolox.sh \
  configs/yolox/bop_pbr/yolox_x_640_ranger_10e_ycbv33_mixed100k_toothpaste_finetune_bs32.py \
  0 train.init_checkpoint=models/detector_80k.pth

bash det/yolox/tools/train_yolox.sh \
  configs/yolox/bop_pbr/yolox_x_640_ranger_10e_ycbv33_pose120k_corpus_finetune_bs32.py \
  0 train.init_checkpoint=models/detector_100k.pth
```

The detector configuration sets the datasets, total batch size, learning rate, augmentation, evaluation interval, and output directory. The explicit `train.init_checkpoint` override prevents an old machine-specific output path from being used. For the earlier stages, inspect the `50k` base configuration and `yolox_x_640_ranger_20e_ycbv33_old45k_pilemix27k_finetune_bs32.py`, then supply the intended initial checkpoint.

The 11-class pose model is trained independently for each corpus from an ImageNet-initialized ConvNeXt backbone, rather than inheriting custom pose weights from a smaller corpus. The 120k configuration specifies 115k training images, a fixed 5k balanced validation set, and 40 epochs:

```bash
bash core/gdrn_modeling/train_gdrn.sh \
  configs/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_11_no_peach_corpus120k_balancedval_scratch40e_bs32_pose_safe_v3.py \
  0
```

The selected pose weights are `models/pose_120k.pth`. Validation was used for checkpoint choice, so scores from that holdout should not be presented as an independent test estimate. For strict final testing, evaluate frozen selected checkpoints on a separately generated set that played no role in training or selection.

## 7. Troubleshooting

- A `.pth` file that is only a few hundred bytes is an LFS pointer. Run `git lfs pull`, then `cd models && sha256sum -c SHA256SUMS`.
- Missing dataset registration or `xyz_crop` errors mean the training corpus has not been generated and prepared in the expected BOP layout.
- Missing YCB-V models in combined mode are resolved by installing the authors' assets. The `--new-objects-only` release example does not need the YCB-V pose checkpoint.
- A RealSense stream can provide `640` by `480` frames while YOLOX uses `640` by `640` letterboxed input. These dimensions refer to different pipeline stages.
- Depth correction and temporal filters change the projected hulls. For raw-network diagnostics, run the underlying inference module with the relevant postprocessing options disabled instead of treating the V5 video as raw output.
