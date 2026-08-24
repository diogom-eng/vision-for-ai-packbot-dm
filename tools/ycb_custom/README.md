# Custom YCB Orange PBR

## Current input

The orange reconstruction is at:

```text
datasets/BOP_DATASETS/ycb_custom/017_orange/
  clouds/merged_cloud.ply
  poisson/{textured.obj,textured.mtl,textured.png,...}
  tsdf/{textured.obj,textured.mtl,textured.png,...}
```

The `tsdf/textured.obj` mesh is in meters and has an approximate diameter of
`127.305 mm`.

## Setup

Install BlenderProc. It will download/manage Blender on first use unless you
point it at an existing Blender install.

```bash
python -m pip install blenderproc
blenderproc quickstart
```

If you already have Blender installed somewhere outside `PATH`, run BlenderProc
with `--custom-blender-path /path/to/blender`.

## Prepare model files

```bash
python tools/ycb_custom/prepare_orange_bop_model.py
```

This writes:

```text
datasets/BOP_DATASETS/ycb_custom/models/obj_000017.obj
datasets/BOP_DATASETS/ycb_custom/models/obj_000017.mtl
datasets/BOP_DATASETS/ycb_custom/models/obj_000017.png
datasets/BOP_DATASETS/ycb_custom/models/models_info.json
```

## Render PBR training data

```bash
blenderproc run tools/ycb_custom/render_orange_bop.py --num-images 1000
```

Expected output (write_bop receives datasets/BOP_DATASETS and appends ycb_custom/train_pbr):

```text
datasets/BOP_DATASETS/ycb_custom/train_pbr/000000/
  rgb/*.jpg
  depth/*.png
  mask/*.png
  mask_visib/*.png
  scene_gt.json
  scene_gt_info.json
  scene_camera.json
```

The current script renders the orange alone with randomized object/camera poses
and randomized point lighting. It writes BOP annotations via
`bproc.writer.write_bop`.


## Render YCBV + orange preview

Use this when the detector should see the orange together with the original 21 YCB-Video objects in the same synthetic image. In this combined dataset the orange uses `obj_id=22`, because YCB-Video already uses `obj_id=17` for scissors. The multi-object renderer cycles through procedural bricks, grass, and tile backgrounds.

```bash
/home/diogomartins/miniconda3/bin/blenderproc run tools/ycb_custom/render_ycbv_orange_bop.py --num-images 20 --dataset-name ycbv_orange_bg_preview
```

Preview output:

```text
datasets/BOP_DATASETS/ycbv_orange_bg_preview/train_pbr/000000/
  rgb/*.jpg
  depth/*.png
  mask/*.png
  mask_visib/*.png
  scene_gt.json
  scene_gt_info.json
  scene_gt_coco.json
  scene_camera.json
```

For a larger generation run, change only the number of images and dataset name, for example:

```bash
/home/diogomartins/miniconda3/bin/blenderproc run tools/ycb_custom/render_ycbv_orange_bop.py --num-images 2000 --dataset-name ycbv_orange
```
