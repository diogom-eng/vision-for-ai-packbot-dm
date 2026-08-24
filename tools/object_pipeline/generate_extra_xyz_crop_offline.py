#!/usr/bin/env python3
"""Generate offline xyz_crop files for several objects in one dataset pass."""

import argparse
import os
import os.path as osp

import cv2
import mmcv
import numpy as np
from tqdm import tqdm


def atomic_dump(data, save_path):
    tmp_path = f"{save_path}.tmp.{os.getpid()}.pkl"
    try:
        mmcv.dump(data, tmp_path)
        os.replace(tmp_path, save_path)
    finally:
        if osp.exists(tmp_path):
            os.remove(tmp_path)


def calc_xyz_from_depth(depth_m, R, t_m, K):
    h, w = depth_m.shape
    ys, xs = np.indices((h, w), dtype=np.float32)
    z = depth_m.astype(np.float32)
    x = (xs - K[0, 2]) * z / K[0, 0]
    y = (ys - K[1, 2]) * z / K[1, 1]
    xyz_cam = np.stack([x, y, z], axis=-1)
    xyz_obj = (xyz_cam.reshape(-1, 3) - t_m.reshape(1, 3)) @ R
    return xyz_obj.reshape(h, w, 3).astype(np.float32)


def generate_scene(scene_root, scene_id, obj_ids, overwrite=False):
    gt = mmcv.load(osp.join(scene_root, "scene_gt.json"))
    cam = mmcv.load(osp.join(scene_root, "scene_camera.json"))
    xyz_root = osp.join(osp.dirname(scene_root), "xyz_crop", f"{scene_id:06d}")
    mmcv.mkdir_or_exist(xyz_root)

    written = 0
    skipped = 0
    for str_im_id, annos in tqdm(gt.items(), desc=f"scene {scene_id:06d}", leave=False):
        im_id = int(str_im_id)
        depth_path = osp.join(scene_root, "depth", f"{im_id:06d}.png")
        depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            raise FileNotFoundError(depth_path)

        K = np.array(cam[str_im_id]["cam_K"], dtype=np.float32).reshape(3, 3)
        depth_scale = float(cam[str_im_id].get("depth_scale", 1.0))
        depth_m = depth_raw.astype(np.float32) * depth_scale / 1000.0
        if np.issubdtype(depth_raw.dtype, np.integer):
            depth_sentinel = np.iinfo(depth_raw.dtype).max
            valid_depth = (depth_raw > 0) & (depth_raw < depth_sentinel)
        else:
            valid_depth = np.isfinite(depth_raw) & (depth_raw > 0)

        for anno_i, anno in enumerate(annos):
            if int(anno["obj_id"]) not in obj_ids:
                continue

            save_path = osp.join(xyz_root, f"{im_id:06d}_{anno_i:06d}-xyz.pkl")
            if osp.exists(save_path) and not overwrite:
                skipped += 1
                continue

            mask_path = osp.join(scene_root, "mask_visib", f"{im_id:06d}_{anno_i:06d}.png")
            mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise FileNotFoundError(mask_path)
            mask = mask > 0

            if mask.sum() == 0:
                xyz_info = {
                    "xyz_crop": np.zeros((1, 1, 3), dtype=np.float16),
                    "xyxy": [0, 0, 0, 0],
                }
            else:
                R = np.array(anno["cam_R_m2c"], dtype=np.float32).reshape(3, 3)
                t_m = np.array(anno["cam_t_m2c"], dtype=np.float32) / 1000.0
                xyz = calc_xyz_from_depth(depth_m, R, t_m, K)
                # BlenderProc stores invalid/background depth as the integer
                # maximum (usually 65535). Keeping it would create object
                # coordinates tens of metres away at silhouette pixels.
                xyz[~(mask & valid_depth)] = 0

                ys, xs = np.where(mask)
                x1, x2 = int(xs.min()), int(xs.max())
                y1, y2 = int(ys.min()), int(ys.max())
                xyz_info = {
                    "xyz_crop": xyz[y1 : y2 + 1, x1 : x2 + 1].astype(np.float16),
                    "xyxy": [x1, y1, x2, y2],
                }

            atomic_dump(xyz_info, save_path)
            written += 1

    return written, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="datasets/BOP_DATASETS/ycbv_orange_extra_26_lod_50000/train_pbr")
    parser.add_argument("--obj-ids", default="23,24,25,26", help="Comma-separated BOP object IDs")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-scenes", type=int, default=0)
    args = parser.parse_args()

    obj_ids = {int(value) for value in args.obj_ids.split(",") if value.strip()}
    if not obj_ids:
        raise ValueError("--obj-ids must contain at least one object ID")

    scenes = sorted(
        int(s)
        for s in os.listdir(args.dataset_root)
        if s.isdigit() and osp.exists(osp.join(args.dataset_root, s, "scene_gt.json"))
    )
    if args.max_scenes > 0:
        scenes = scenes[: args.max_scenes]

    total_written = 0
    total_skipped = 0
    for scene_id in tqdm(scenes, desc="scenes"):
        scene_root = osp.join(args.dataset_root, f"{scene_id:06d}")
        written, skipped = generate_scene(scene_root, scene_id, obj_ids, overwrite=args.overwrite)
        total_written += written
        total_skipped += skipped

    print(f"done for obj_ids={sorted(obj_ids)}: wrote {total_written} xyz files, skipped {total_skipped} existing files")


if __name__ == "__main__":
    main()
