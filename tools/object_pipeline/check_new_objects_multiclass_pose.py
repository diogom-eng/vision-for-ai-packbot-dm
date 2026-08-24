#!/usr/bin/env python3
"""Preflight checks for the 12-class custom-object GDRNPP training."""

import argparse
import os
import os.path as osp
import shutil
import sys
from collections import Counter

import mmcv


ROOT = osp.normpath(osp.join(osp.dirname(osp.abspath(__file__)), "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


OBJ_IDS = tuple(range(22, 34))
MODEL_GROUPS = {
    22: "datasets/BOP_DATASETS/ycbv_orange_centered/models",
    23: "datasets/BOP_DATASETS/ycbv_extra_objects/models",
    24: "datasets/BOP_DATASETS/ycbv_extra_objects/models",
    25: "datasets/BOP_DATASETS/ycbv_extra_objects/models",
    26: "datasets/BOP_DATASETS/ycbv_extra_objects/models",
    27: "datasets/BOP_DATASETS/ycbv_fruit_objects/models",
    28: "datasets/BOP_DATASETS/ycbv_fruit_objects/models",
    29: "datasets/BOP_DATASETS/ycbv_fruit_objects/models",
    30: "datasets/BOP_DATASETS/ycbv_fruit_objects/models",
    31: "datasets/BOP_DATASETS/ycbv_fruit_objects/models",
    32: "datasets/BOP_DATASETS/ycbv_fruit_objects/models",
    33: "datasets/BOP_DATASETS/ycbv_fruit_objects/models",
}


def absolute(path):
    return path if osp.isabs(path) else osp.join(ROOT, path)


def require_file(path, errors):
    if not osp.isfile(path):
        errors.append(f"missing file: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        default="datasets/BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr",
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "output/gdrn/ycbvNewPbr/"
            "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
            "new_objects_12_authors40e"
        ),
    )
    parser.add_argument("--quick", action="store_true", help="Count XYZ files without checking every expected path.")
    parser.add_argument("--min-free-gb", type=float, default=15.0)
    args = parser.parse_args()

    errors = []
    warnings = []
    dataset_root = absolute(args.dataset_root)
    xyz_root = osp.join(dataset_root, "xyz_crop")
    output_dir = absolute(args.output_dir)

    scenes = sorted(
        name
        for name in os.listdir(dataset_root) if name.isdigit() and osp.isdir(osp.join(dataset_root, name))
    ) if osp.isdir(dataset_root) else []
    if len(scenes) != 50:
        errors.append(f"expected 50 scenes, found {len(scenes)} in {dataset_root}")

    expected_xyz = 0
    object_counts = Counter()
    expected_paths = []
    rgb_count = 0
    for scene in scenes:
        scene_root = osp.join(dataset_root, scene)
        gt_path = osp.join(scene_root, "scene_gt.json")
        require_file(gt_path, errors)
        if not osp.isfile(gt_path):
            continue
        gt = mmcv.load(gt_path)
        rgb_count += len(gt)
        for image_id, annotations in gt.items():
            for annotation_index, annotation in enumerate(annotations):
                obj_id = int(annotation["obj_id"])
                if obj_id not in OBJ_IDS:
                    continue
                object_counts[obj_id] += 1
                expected_xyz += 1
                if not args.quick:
                    expected_paths.append(
                        osp.join(
                            xyz_root,
                            scene,
                            f"{int(image_id):06d}_{annotation_index:06d}-xyz.pkl",
                        )
                    )

    if rgb_count != 50000:
        errors.append(f"expected 50000 rendered images, found {rgb_count}")
    for obj_id in OBJ_IDS:
        if object_counts[obj_id] == 0:
            errors.append(f"dataset has no annotations for obj_id={obj_id}")

    if not osp.isdir(xyz_root):
        errors.append(f"missing XYZ root: {xyz_root}")
        actual_xyz = 0
    else:
        actual_xyz = sum(
            filename.endswith("-xyz.pkl")
            for _, _, filenames in os.walk(xyz_root, followlinks=True)
            for filename in filenames
        )
        if actual_xyz != expected_xyz:
            errors.append(f"XYZ count mismatch: expected {expected_xyz}, found {actual_xyz}")
        if not args.quick:
            missing_xyz = [path for path in expected_paths if not osp.isfile(path)]
            if missing_xyz:
                errors.append(
                    f"{len(missing_xyz)} expected XYZ files are missing; first missing: {missing_xyz[0]}"
                )

    for obj_id, relative_model_dir in MODEL_GROUPS.items():
        model_dir = absolute(relative_model_dir)
        require_file(osp.join(model_dir, f"obj_{obj_id:06d}.ply"), errors)
        info_path = osp.join(model_dir, "models_info.json")
        fps_path = osp.join(model_dir, "fps_points.pkl")
        require_file(info_path, errors)
        require_file(fps_path, errors)
        if osp.isfile(info_path) and str(obj_id) not in mmcv.load(info_path):
            errors.append(f"models_info.json has no key {obj_id}: {info_path}")
        if osp.isfile(fps_path):
            fps_data = mmcv.load(fps_path)
            if str(obj_id) not in fps_data:
                errors.append(f"fps_points.pkl has no key {obj_id}: {fps_path}")
            elif "fps64_and_center" not in fps_data[str(obj_id)]:
                errors.append(f"fps_points.pkl has no fps64_and_center for {obj_id}: {fps_path}")

    voc_root = absolute("datasets/VOCdevkit/VOC2012")
    require_file(osp.join(voc_root, "ImageSets/Main/diningtable_trainval.txt"), errors)
    if not osp.isdir(osp.join(voc_root, "JPEGImages")):
        errors.append(f"missing VOC JPEGImages: {osp.join(voc_root, 'JPEGImages')}")

    output_parent = output_dir
    while not osp.exists(output_parent):
        next_parent = osp.dirname(output_parent)
        if next_parent == output_parent:
            break
        output_parent = next_parent
    free_gb = shutil.disk_usage(output_parent).free / (1024**3)
    if free_gb < args.min_free_gb:
        errors.append(
            f"only {free_gb:.1f} GiB free for output under {output_parent}; "
            f"require at least {args.min_free_gb:.1f} GiB"
        )

    if osp.islink(xyz_root):
        warnings.append(f"XYZ root is a symlink to {osp.realpath(xyz_root)}; training speed depends on that disk")

    print(f"dataset scenes: {len(scenes)}")
    print(f"rendered images: {rgb_count}")
    print(f"custom annotations / expected XYZ: {expected_xyz}")
    print(f"actual XYZ files: {actual_xyz}")
    print("annotations per object: " + ", ".join(f"{obj_id}={object_counts[obj_id]}" for obj_id in OBJ_IDS))
    print(f"output free space: {free_gb:.1f} GiB")
    for warning in warnings:
        print(f"WARNING: {warning}")
    if errors:
        print("\nPreflight failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        raise SystemExit(1)
    print("Preflight passed.")


if __name__ == "__main__":
    main()
