# New Objects Class-Aware GDRNPP

This recipe trains one GDRNPP model for the 12 added objects (BOP IDs 22-33),
excluding the original 21 YCB-V objects.

## Training recipe

The final config follows the released YCB-V class-aware GDRNPP config:

- ConvNeXt-base backbone pretrained on ImageNet
- class-aware XYZ, visible/amodal mask, and region heads
- shared Patch-PnP head
- input/output resolutions of 256/64
- 64 surface regions
- Ranger, learning rate `8e-4`, weight decay `0.01`
- flat-and-cosine schedule, annealing from 72% of training
- 1000 warmup iterations
- batch size 32, 40 epochs, 4 workers (adapted to the training server)
- background replacement probability 0.5 using VOC2012
- strong color augmentation probability 0.8

Offline XYZ crops are used because EGL online rendering has not been reliable on
the training server.

## Required server data

- `datasets/BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr`
- PLY models and `models_info.json` for IDs 22-33
- `fps_points.pkl` in each of the three model directories
- one `xyz_crop/*-xyz.pkl` per custom-object annotation
- `datasets/VOCdevkit/VOC2012`

The current 50k render normally produces 12 custom instances per image, so the
expected total is 600,000 XYZ files. This can require roughly 250 GiB. Keeping
XYZ on `/media` through a symlink preserves correctness but can reduce data
loading speed.

## Prepare FPS points

```bash
python tools/object_pipeline/prepare_extra_gdrn_models.py \
  --models-dir datasets/BOP_DATASETS/ycbv_orange_centered/models \
  --obj-ids 22

python tools/object_pipeline/prepare_extra_gdrn_models.py \
  --models-dir datasets/BOP_DATASETS/ycbv_extra_objects/models \
  --obj-ids 23,24,25,26

python tools/object_pipeline/prepare_extra_gdrn_models.py \
  --models-dir datasets/BOP_DATASETS/ycbv_fruit_objects/models \
  --obj-ids 27,28,29,30,31,32,33
```

## Generate XYZ

```bash
python tools/object_pipeline/generate_extra_xyz_crop_offline.py \
  --dataset-root datasets/BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr \
  --obj-ids 22,23,24,25,26,27,28,29,30,31,32,33
```

Verify the total while following symlinks:

```bash
find -L datasets/BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr/xyz_crop \
  -name '*-xyz.pkl' | wc -l
```

## Validate and train

```bash
python tools/object_pipeline/check_new_objects_multiclass_pose.py
bash tools/object_pipeline/train_new_objects_12_gdrn.sh 0
```

The launcher resumes automatically when `last_checkpoint` exists. Checkpoints
are written every five epochs, with the five newest periodic checkpoints kept.
