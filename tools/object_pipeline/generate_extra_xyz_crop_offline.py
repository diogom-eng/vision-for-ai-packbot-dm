#!/usr/bin/env python3
"""Generate offline xyz_crop files for several objects in one dataset pass."""

import argparse
import os
import os.path as osp
import sys
from collections import defaultdict

import cv2
import mmcv
import numpy as np
from tqdm import tqdm

ROOT = osp.normpath(osp.join(osp.dirname(osp.abspath(__file__)), "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lib.pysixd import inout


def model_path_for_object(obj_id, args):
    if obj_id == 22:
        model_dir = args.orange_models_dir
    elif 23 <= obj_id <= 26:
        model_dir = args.extra_models_dir
    elif 27 <= obj_id <= 33:
        model_dir = args.fruit_models_dir
    else:
        raise ValueError(f"No custom model directory configured for obj_id={obj_id}")
    return osp.join(model_dir, f"obj_{obj_id:06d}.ply")


def load_model_bounds(obj_ids, args):
    bounds = {}
    for obj_id in sorted(obj_ids):
        model_path = model_path_for_object(obj_id, args)
        if not osp.exists(model_path):
            raise FileNotFoundError(model_path)
        points = np.asarray(inout.load_ply(model_path, vertex_scale=1.0)["pts"], dtype=np.float32)
        bounds[obj_id] = (points.min(axis=0), points.max(axis=0))
    return bounds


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


def calc_xyz_crop_from_depth(depth_m, R, t_m, K, xyxy):
    """Transform only the object crop instead of the complete camera image."""
    x1, y1, x2, y2 = xyxy
    z = depth_m[y1 : y2 + 1, x1 : x2 + 1].astype(np.float32)
    ys, xs = np.indices(z.shape, dtype=np.float32)
    xs += x1
    ys += y1
    x = (xs - K[0, 2]) * z / K[0, 0]
    y = (ys - K[1, 2]) * z / K[1, 1]
    xyz_cam = np.stack([x, y, z], axis=-1)
    xyz_obj = (xyz_cam.reshape(-1, 3) - t_m.reshape(1, 3)) @ R
    return xyz_obj.reshape(*z.shape, 3).astype(np.float32)


def generate_scene(
    scene_root,
    scene_id,
    obj_ids,
    model_bounds,
    bounds_margin_m,
    max_outside_fraction,
    stats,
    min_visib_fract,
    min_visible_pixels,
    relaxed_obj_ids,
    relaxed_max_outside_fraction,
    skip_high_outside,
    overwrite=False,
):
    gt = mmcv.load(osp.join(scene_root, "scene_gt.json"))
    gt_info = mmcv.load(osp.join(scene_root, "scene_gt_info.json"))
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
            obj_id = int(anno["obj_id"])
            if obj_id not in obj_ids:
                continue
            if float(gt_info[str_im_id][anno_i].get("visib_fract", 1.0)) <= min_visib_fract:
                skipped += 1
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

            if int(mask.sum()) <= min_visible_pixels:
                skipped += 1
                continue

            if mask.sum() == 0:
                xyz_info = {
                    "xyz_crop": np.zeros((1, 1, 3), dtype=np.float16),
                    "xyxy": [0, 0, 0, 0],
                }
            else:
                ys, xs = np.where(mask)
                x1, x2 = int(xs.min()), int(xs.max())
                y1, y2 = int(ys.min()), int(ys.max())
                R = np.array(anno["cam_R_m2c"], dtype=np.float32).reshape(3, 3)
                t_m = np.array(anno["cam_t_m2c"], dtype=np.float32) / 1000.0
                xyxy = [x1, y1, x2, y2]
                xyz_crop = calc_xyz_crop_from_depth(depth_m, R, t_m, K, xyxy)
                # BlenderProc stores invalid/background depth as the integer
                # maximum (usually 65535). Keeping it would create object
                # coordinates tens of metres away at silhouette pixels.
                crop_mask = mask[y1 : y2 + 1, x1 : x2 + 1]
                crop_valid_depth = valid_depth[y1 : y2 + 1, x1 : x2 + 1]
                valid_object_pixels = crop_mask & crop_valid_depth
                xyz_crop[~valid_object_pixels] = 0

                model_min, model_max = model_bounds[obj_id]
                lower = model_min - bounds_margin_m
                upper = model_max + bounds_margin_m
                object_points = xyz_crop[valid_object_pixels]
                inside = np.all((object_points >= lower) & (object_points <= upper), axis=1)
                outside_fraction = float(1.0 - inside.mean()) if len(inside) else 0.0
                stats[obj_id]["points"] += int(len(inside))
                stats[obj_id]["outside"] += int((~inside).sum())
                stats[obj_id]["instances"] += 1
                stats[obj_id]["max_fraction"] = max(stats[obj_id]["max_fraction"], outside_fraction)
                allowed_outside_fraction = (
                    relaxed_max_outside_fraction if obj_id in relaxed_obj_ids else max_outside_fraction
                )
                if outside_fraction > allowed_outside_fraction:
                    message = (
                        f"scene={scene_id:06d} image={im_id:06d} instance={anno_i:06d} "
                        f"obj={obj_id}: {outside_fraction:.1%} XYZ points lie outside the mesh bounds; "
                        "check pose, depth alignment, units, and model origin"
                    )
                    if skip_high_outside:
                        stats[obj_id]["skipped_high_outside"] += 1
                        print(f"WARNING: skipping contaminated XYZ instance: {message}")
                        continue
                    raise ValueError(message)
                if np.any(~inside):
                    valid_y, valid_x = np.where(valid_object_pixels)
                    xyz_crop[valid_y[~inside], valid_x[~inside]] = 0

                xyz_info = {
                    "xyz_crop": xyz_crop.astype(np.float16),
                    "xyxy": xyxy,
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
    parser.add_argument(
        "--min-visib-fract",
        type=float,
        default=0.0,
        help="Skip instances at or below this visible fraction (GDRN uses a strict > threshold).",
    )
    parser.add_argument(
        "--min-visible-pixels",
        type=int,
        default=0,
        help="Skip masks at or below this pixel count, matching dataset registration.",
    )
    parser.add_argument(
        "--scene-ids",
        default="",
        help="Optional comma/range selection, for example 0-44 or 0,2,7-9.",
    )
    parser.add_argument(
        "--orange-models-dir",
        default="datasets/BOP_DATASETS/ycbv_orange_centered/models",
    )
    parser.add_argument(
        "--extra-models-dir",
        default="datasets/BOP_DATASETS/ycbv_extra_objects/models",
    )
    parser.add_argument(
        "--fruit-models-dir",
        default="datasets/BOP_DATASETS/ycbv_fruit_objects/models",
    )
    parser.add_argument(
        "--mesh-bounds-margin-mm",
        type=float,
        default=1.0,
        help="Tolerance around the model AABB before silhouette-edge XYZ points are rejected.",
    )
    parser.add_argument(
        "--max-outside-fraction",
        type=float,
        default=0.50,
        help=(
            "Abort an instance when more than this fraction lies outside the mesh bounds. "
            "A value of 0.50 matches the validator's minimum retained-visible fraction."
        ),
    )
    parser.add_argument(
        "--relaxed-obj-ids",
        default="",
        help="Objects allowed to use --relaxed-max-outside-fraction after depth-edge filtering.",
    )
    parser.add_argument("--relaxed-max-outside-fraction", type=float, default=0.70)
    parser.add_argument(
        "--skip-high-outside",
        action="store_true",
        help="Skip an instance instead of aborting when its depth-derived XYZ is too contaminated.",
    )
    args = parser.parse_args()

    obj_ids = {int(value) for value in args.obj_ids.split(",") if value.strip()}
    relaxed_obj_ids = {int(value) for value in args.relaxed_obj_ids.split(",") if value.strip()}
    if not obj_ids:
        raise ValueError("--obj-ids must contain at least one object ID")
    model_bounds = load_model_bounds(obj_ids, args)
    bounds_margin_m = args.mesh_bounds_margin_mm / 1000.0
    stats = defaultdict(
        lambda: {
            "points": 0,
            "outside": 0,
            "instances": 0,
            "max_fraction": 0.0,
            "skipped_high_outside": 0,
        }
    )

    scenes = sorted(
        int(s)
        for s in os.listdir(args.dataset_root)
        if s.isdigit() and osp.exists(osp.join(args.dataset_root, s, "scene_gt.json"))
    )
    if args.scene_ids:
        selected = set()
        for token in args.scene_ids.split(","):
            token = token.strip()
            if not token:
                continue
            if "-" in token:
                start, end = (int(value) for value in token.split("-", 1))
                selected.update(range(start, end + 1))
            else:
                selected.add(int(token))
        scenes = [scene for scene in scenes if scene in selected]
    if args.max_scenes > 0:
        scenes = scenes[: args.max_scenes]

    total_written = 0
    total_skipped = 0
    for scene_id in tqdm(scenes, desc="scenes"):
        scene_root = osp.join(args.dataset_root, f"{scene_id:06d}")
        written, skipped = generate_scene(
            scene_root,
            scene_id,
            obj_ids,
            model_bounds,
            bounds_margin_m,
            args.max_outside_fraction,
            stats,
            args.min_visib_fract,
            args.min_visible_pixels,
            relaxed_obj_ids,
            args.relaxed_max_outside_fraction,
            args.skip_high_outside,
            overwrite=args.overwrite,
        )
        total_written += written
        total_skipped += skipped

    print(f"done for obj_ids={sorted(obj_ids)}: wrote {total_written} xyz files, skipped {total_skipped} existing files")
    for obj_id in sorted(stats):
        item = stats[obj_id]
        outside_fraction = item["outside"] / max(item["points"], 1)
        print(
            f"obj_id={obj_id}: filtered {item['outside']}/{item['points']} "
            f"({outside_fraction:.3%}) out-of-mesh points across {item['instances']} instances; "
            f"worst instance={item['max_fraction']:.3%}; "
            f"skipped contaminated instances={item['skipped_high_outside']}"
        )


if __name__ == "__main__":
    main()
