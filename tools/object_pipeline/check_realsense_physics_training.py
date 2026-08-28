#!/usr/bin/env python3
"""Preflight checks for the 30k-general + 20k-lab training dataset."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from lib.pysixd import inout


CUSTOM_IDS = tuple(range(22, 34))


def count_xyz_files(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(
        filename.endswith("-xyz.pkl")
        for _, _, filenames in os.walk(root, followlinks=True)
        for filename in filenames
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr"))
    parser.add_argument("--camera-profile", type=Path, default=Path("configs/camera/camera_profile_realsense_lab.json"))
    parser.add_argument(
        "--yolo-config",
        type=Path,
        default=Path(
            "configs/yolox/bop_pbr/"
            "yolox_x_640_augCozyAAEhsv_ranger_30_epochs_"
            "ycbv33_realsense_physics_train45k_val5k_bs32.py"
        ),
    )
    parser.add_argument(
        "--gdrn-config",
        type=Path,
        default=Path(
            "configs/gdrn/ycbvNewPbr/"
            "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
            "new_objects_12_realsense_physics_45k_authors40e.py"
        ),
    )
    parser.add_argument("--require-xyz", action="store_true")
    parser.add_argument("--expected-images", type=int, default=50000)
    parser.add_argument("--expected-scenes", type=int, default=50)
    parser.add_argument("--min-free-gib", type=float, default=15.0)
    args = parser.parse_args()

    errors = []
    root = args.dataset_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    profile = json.loads(args.camera_profile.read_text(encoding="utf-8"))["render_color"]
    expected_K = np.asarray(profile["K"], dtype=np.float64).reshape(3, 3)

    scenes = sorted(path for path in root.iterdir() if path.is_dir() and path.name.isdigit())
    if len(scenes) != args.expected_scenes:
        errors.append(f"scene count {len(scenes)} != {args.expected_scenes}")

    image_count = 0
    annotations = Counter()
    camera_mismatches = 0
    for scene in scenes:
        for filename in ("scene_gt.json", "scene_gt_info.json", "scene_camera.json"):
            if not (scene / filename).is_file():
                errors.append(f"missing {scene / filename}")
        if errors and not (scene / "scene_gt.json").is_file():
            continue
        gt = json.loads((scene / "scene_gt.json").read_text(encoding="utf-8"))
        cameras = json.loads((scene / "scene_camera.json").read_text(encoding="utf-8"))
        rgb_count = len(list((scene / "rgb").glob("*.jpg")))
        depth_count = len(list((scene / "depth").glob("*.png")))
        if rgb_count != len(gt) or depth_count != len(gt):
            errors.append(f"{scene.name}: gt/rgb/depth={len(gt)}/{rgb_count}/{depth_count}")
        image_count += len(gt)
        for image_key, instances in gt.items():
            K = np.asarray(cameras[image_key]["cam_K"], dtype=np.float64).reshape(3, 3)
            if not np.allclose(K, expected_K, atol=1e-4, rtol=1e-6):
                camera_mismatches += 1
            annotations.update(int(instance["obj_id"]) for instance in instances)

    if image_count != args.expected_images:
        errors.append(f"image count {image_count} != {args.expected_images}")
    if camera_mismatches:
        errors.append(f"camera profile mismatches: {camera_mismatches}")
    for obj_id in CUSTOM_IDS:
        if annotations[obj_id] != args.expected_images:
            errors.append(f"obj_id={obj_id} annotations={annotations[obj_id]} != {args.expected_images}")

    xyz_root = root / "xyz_crop"
    xyz_count = count_xyz_files(xyz_root)
    expected_xyz = args.expected_images * len(CUSTOM_IDS)
    if args.require_xyz and xyz_count != expected_xyz:
        errors.append(f"XYZ count {xyz_count} != {expected_xyz}")

    required_files = [
        Path("datasets/BOP_DATASETS/ycbv_orange_centered/models/fps_points.pkl"),
        Path("datasets/BOP_DATASETS/ycbv_extra_objects/models/fps_points.pkl"),
        Path("datasets/BOP_DATASETS/ycbv_fruit_objects/models/fps_points.pkl"),
        args.yolo_config,
        args.gdrn_config,
    ]
    for path in required_files:
        if not path.is_file():
            errors.append(f"missing {path}")

    model_roots = {
        22: Path("datasets/BOP_DATASETS/ycbv_orange_centered/models"),
        **{obj_id: Path("datasets/BOP_DATASETS/ycbv_extra_objects/models") for obj_id in range(23, 27)},
        **{obj_id: Path("datasets/BOP_DATASETS/ycbv_fruit_objects/models") for obj_id in range(27, 34)},
    }
    for obj_id, model_root in model_roots.items():
        model_path = model_root / f"obj_{obj_id:06d}.ply"
        if not model_path.is_file():
            errors.append(f"missing {model_path}")
            continue
        try:
            inout.load_ply(str(model_path), vertex_scale=1.0)
        except (OSError, ValueError) as exc:
            errors.append(f"GDRN-incompatible model {model_path}: {exc}")

    disk = shutil.disk_usage(root)
    free_space_gib = disk.free / 1024**3
    if free_space_gib < args.min_free_gib:
        errors.append(f"free space {free_space_gib:.2f} GiB < {args.min_free_gib:.2f} GiB")
    report = {
        "dataset_root": str(root),
        "scenes": len(scenes),
        "images": image_count,
        "general_train_images": min(image_count, 30000),
        "lab_train_images": max(0, min(image_count, 45000) - 30000),
        "lab_validation_images": max(0, image_count - 45000),
        "custom_annotations": {str(obj_id): annotations[obj_id] for obj_id in CUSTOM_IDS},
        "xyz_files": xyz_count,
        "expected_xyz_files": expected_xyz,
        "free_space_gib": round(free_space_gib, 2),
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)
    print("Preflight passed.")


if __name__ == "__main__":
    main()
