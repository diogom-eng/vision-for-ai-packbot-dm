# RealSense Physics Training Pipeline

## Dataset design

- Total: 50,000 images at 640x360 using the RealSense intrinsics.
- Scenes 000000-000029: 30,000 general physical renders.
- Scenes 000030-000044: 15,000 lab-specific physical renders used for training.
- Scenes 000045-000049: 5,000 lab-specific renders held out for validation.
- Effective optimizer split: 45,000 train / 5,000 validation.
- Every image contains objects 22-33 and ten sampled YCBV objects. The YCBV sample changes per chunk.
- Gravity, rigid-body collision, friction, occlusion and physically valid resting poses are enabled.

The held-out 5k must never be included in the detector or pose training loaders.

## Verified camera profile

`configs/camera/camera_profile_realsense_lab.json` was extracted from the available rosbags. All bags reported the same color intrinsics. The render profile is:

```text
resolution: 640 x 360
fx, fy:     461.152283, 461.178925
cx, cy:     314.941956, 182.101074
depth scale: 0.001 m
```

Regenerate it only if the camera or stream profile changes:

```bash
python tools/object_pipeline/extract_realsense_camera_profile.py \
  $(find my_test_scene/rosbags -type f -name '*.bag' | sort) \
  --output configs/camera/camera_profile_realsense_lab.json
```

## Transfer to the server

Run from the repository root on the lab PC. `-R` preserves every parent directory.

```bash
REMOTE='diogo_martins@[REDACTED_LAB_IPV6]:~/projects/gdrnpp_bop2022/'

rsync -ahR --progress -e 'ssh -p 2215' \
  ./configs/camera/camera_profile_realsense_lab.json \
  ./configs/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv33_realsense_physics_train45k_val5k_bs32.py \
  ./configs/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_realsense_physics_45k_authors40e.py \
  ./core/gdrn_modeling/engine/gdrn_evaluator.py \
  ./core/gdrn_modeling/engine/gdrn_custom_evaluator.py \
  ./tools/object_pipeline/render_ycbv33_realsense_physics.py \
  ./tools/object_pipeline/render_ycbv33_realsense_physics_50k.sh \
  ./tools/object_pipeline/prepare_extra_gdrn_models.py \
  ./tools/object_pipeline/generate_extra_xyz_crop_offline.py \
  ./tools/object_pipeline/validate_bop_xyz_crops.py \
  ./tools/object_pipeline/check_realsense_physics_training.py \
  ./tools/object_pipeline/evaluate_bop_pose_val.py \
  ./tools/object_pipeline/run_realsense_physics_pipeline.sh \
  ./tools/object_pipeline/ycbv_orange_extra_fruit_pbr.py \
  ./tools/object_pipeline/gdrn_ycbv_new_pbr.py \
  "$REMOTE"
```

## Server execution

```bash
cd ~/projects/gdrnpp_bop2022
source /workspace/miniconda/etc/profile.d/conda.sh
conda activate gdrnpp
chmod +x tools/object_pipeline/*realsense_physics*.sh

df -h /workspace /media
tmux new -s realsense_physics
```

Inside tmux, execute one phase at a time:

```bash
bash tools/object_pipeline/run_realsense_physics_pipeline.sh prepare-models
bash tools/object_pipeline/run_realsense_physics_pipeline.sh render
bash tools/object_pipeline/run_realsense_physics_pipeline.sh xyz
bash tools/object_pipeline/run_realsense_physics_pipeline.sh check
GPU=0 bash tools/object_pipeline/run_realsense_physics_pipeline.sh detector
GPU=0 bash tools/object_pipeline/run_realsense_physics_pipeline.sh pose
GPU=0 bash tools/object_pipeline/run_realsense_physics_pipeline.sh pose-csv
bash tools/object_pipeline/run_realsense_physics_pipeline.sh pose-metrics
```

Detach with `Ctrl-b d`; reattach with `tmux attach -t realsense_physics`.

The render phase resumes only at complete 1,000-image chunk boundaries. Detector and pose training can be resumed with:

```bash
RESUME=1 GPU=0 bash tools/object_pipeline/run_realsense_physics_pipeline.sh detector
RESUME=1 GPU=0 bash tools/object_pipeline/run_realsense_physics_pipeline.sh pose
```

## Monitoring

```bash
watch -n 5 'find datasets/BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr -path "*/rgb/*.jpg" -type f | wc -l'
tail -f logs/render_ycbv33_realsense_physics_50000/chunk_*_*.log
watch -n 1 nvidia-smi
htop
```

## Required validation gates

Before training, the preflight must report:

```text
scenes: 50
images: 50000
custom annotations: 50000 for every ID 22-33
XYZ files: 600000
camera profile mismatches: 0
Preflight passed.
```

The XYZ validator checks the crop count, camera intrinsics, rotation matrices and numerical agreement between XYZ Z values and rendered depth. XYZ files are float16 and written atomically, so interrupted writes are not accepted as completed crops.

Pose validation is performed with GT boxes on the held-out scenes, isolating pose quality from detector errors. Results are written to:

```text
output/pose_metrics/ycbv33_realsense_physics_val5k/summary.md
output/pose_metrics/ycbv33_realsense_physics_val5k/per_object.csv
output/pose_metrics/ycbv33_realsense_physics_val5k/per_instance.csv
```

The reported metrics are symmetry-aware MSSD, MSPD and VSD average recall. Missing predictions count as failures; instances with visibility below 10% or at most 64 visible pixels are excluded and reported separately.

## Automatic post-render queue

`run_realsense_physics_training_queue.sh` waits for all 50k BOP images and
then runs detector training, XYZ generation/validation, class-aware pose
training and checkpoint ranking. YOLOX publishes `best_ckpt.pth` using val5k
COCO AP50:95. GDRN retains every 5-epoch checkpoint and publishes
`model_best_bop.pth` using the mean val5k recall of MSSD, MSPD and VSD. The
complete ranking is retained under `checkpoint_validation/`.
