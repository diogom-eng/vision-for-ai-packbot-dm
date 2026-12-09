#!/usr/bin/env python3
"""Validate BOP annotations and offline xyz crops numerically."""

from __future__ import annotations

import argparse
import json
import math
import os
import os.path as osp
import sys
from pathlib import Path

import cv2
import mmcv
import numpy as np

ROOT = osp.normpath(osp.join(osp.dirname(osp.abspath(__file__)), "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lib.pysixd import inout


def parse_ids(value: str) -> set[int]:
    return {int(item) for item in value.split(",") if item.strip()}


def parse_scene_ids(value: str) -> set[int]:
    selected = set()
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start, end = (int(item) for item in token.split("-", 1))
            selected.update(range(start, end + 1))
        else:
            selected.add(int(token))
    return selected


def bbox_from_mask(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def bbox_close(a, b, tolerance: int = 1) -> bool:
    return len(a) == len(b) and all(abs(int(x) - int(y)) <= tolerance for x, y in zip(a, b))


def find_scenes(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and path.name.isdigit() and (path / "scene_gt.json").is_file()
    )


def model_path_for_object(obj_id: int, args) -> Path:
    if obj_id == 22:
        model_dir = args.orange_models_dir
    elif 23 <= obj_id <= 26:
        model_dir = args.extra_models_dir
    elif 27 <= obj_id <= 33:
        model_dir = args.fruit_models_dir
    else:
        raise ValueError(f"No custom model directory configured for obj_id={obj_id}")
    return model_dir / f"obj_{obj_id:06d}.ply"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True, help="Path ending in train_pbr")
    parser.add_argument("--obj-ids", default="22,23,24,25,26,27,28,29,30,31,32,33")
    parser.add_argument("--scene-ids", default="", help="Optional comma/range scene selection.")
    parser.add_argument("--camera-profile", type=Path, default=Path("configs/camera/camera_profile_realsense_lab.json"))
    parser.add_argument(
        "--skip-camera-profile-check",
        action="store_true",
        help="Validate per-frame BOP intrinsics without enforcing one global camera profile.",
    )
    parser.add_argument("--max-checks", type=int, default=2000)
    parser.add_argument(
        "--bbox-tolerance",
        type=int,
        default=1,
        help="Maximum per-coordinate pixel difference between equivalent mask bounding boxes.",
    )
    parser.add_argument(
        "--min-visib-fract",
        type=float,
        default=0.0,
        help="Ignore annotations at or below this visibility, matching the training loader.",
    )
    parser.add_argument("--min-visible-pixels", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2208)
    parser.add_argument("--require-complete-xyz", action="store_true")
    parser.add_argument("--max-xyz-depth-error-mm", type=float, default=3.0)
    parser.add_argument("--min-retained-visible-fraction", type=float, default=0.50)
    parser.add_argument("--orange-models-dir", type=Path, default=Path("datasets/BOP_DATASETS/ycbv_orange_centered/models"))
    parser.add_argument("--extra-models-dir", type=Path, default=Path("datasets/BOP_DATASETS/ycbv_extra_objects/models"))
    parser.add_argument("--fruit-models-dir", type=Path, default=Path("datasets/BOP_DATASETS/ycbv_fruit_objects/models"))
    parser.add_argument("--mesh-bounds-margin-mm", type=float, default=1.0)
    parser.add_argument(
        "--max-outside-fraction",
        type=float,
        default=0.005,
        help="Maximum accepted fraction of nonzero XYZ points outside the model AABB.",
    )
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    obj_ids = parse_ids(args.obj_ids)
    model_bounds = {}
    for obj_id in sorted(obj_ids):
        model_path = model_path_for_object(obj_id, args)
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        points = np.asarray(inout.load_ply(str(model_path), vertex_scale=1.0)["pts"], dtype=np.float32)
        model_bounds[obj_id] = (points.min(axis=0), points.max(axis=0))
    scenes = find_scenes(root)
    if args.scene_ids:
        selected_scenes = parse_scene_ids(args.scene_ids)
        scenes = [path for path in scenes if int(path.name) in selected_scenes]
    if not scenes:
        raise FileNotFoundError(f"No BOP scenes found under {root}")

    expected_K = None
    expected_size = None
    if not args.skip_camera_profile_check and args.camera_profile.is_file():
        profile = json.loads(args.camera_profile.read_text(encoding="utf-8"))["render_color"]
        expected_K = np.asarray(profile["K"], dtype=np.float64).reshape(3, 3)
        expected_size = (int(profile["width"]), int(profile["height"]))

    annotations = []
    image_count = 0
    per_object = {obj_id: 0 for obj_id in sorted(obj_ids)}
    errors = []
    camera_mismatches = 0

    for scene_path in scenes:
        gt = json.loads((scene_path / "scene_gt.json").read_text(encoding="utf-8"))
        info = json.loads((scene_path / "scene_gt_info.json").read_text(encoding="utf-8"))
        camera = json.loads((scene_path / "scene_camera.json").read_text(encoding="utf-8"))
        image_count += len(gt)
        for image_key, instances in gt.items():
            K = np.asarray(camera[image_key]["cam_K"], dtype=np.float64).reshape(3, 3)
            if expected_K is not None and not np.allclose(K, expected_K, atol=1e-4, rtol=1e-6):
                camera_mismatches += 1
            for instance_index, annotation in enumerate(instances):
                obj_id = int(annotation["obj_id"])
                if obj_id not in obj_ids:
                    continue
                instance_info = info[image_key][instance_index]
                if float(instance_info.get("visib_fract", 1.0)) <= args.min_visib_fract:
                    continue
                if int(instance_info.get("px_count_visib", 0)) <= args.min_visible_pixels:
                    continue
                per_object[obj_id] += 1
                annotations.append(
                    (scene_path, int(image_key), instance_index, annotation, instance_info, camera[image_key])
                )

    rng = np.random.default_rng(args.seed)
    if len(annotations) > args.max_checks > 0:
        selected = rng.choice(len(annotations), size=args.max_checks, replace=False)
        checks = [annotations[int(index)] for index in selected]
    else:
        checks = annotations

    xyz_root = root / "xyz_crop"
    actual_xyz_count = sum(1 for _ in xyz_root.rglob("*-xyz.pkl")) if xyz_root.is_dir() else 0
    xyz_depth_errors_mm = []
    rotation_orthogonality = []
    visible_pixels = []
    fully_occluded_count = 0
    outside_fractions = []
    outside_by_object = {obj_id: [] for obj_id in sorted(obj_ids)}
    retained_xyz_fractions = []

    for scene_path, image_id, instance_index, annotation, info, camera in checks:
        scene_id = int(scene_path.name)
        prefix = f"scene={scene_id:06d} image={image_id:06d} instance={instance_index:06d} obj={annotation['obj_id']}"
        image_key = str(image_id)
        mask_path = scene_path / "mask_visib" / f"{image_id:06d}_{instance_index:06d}.png"
        depth_path = scene_path / "depth" / f"{image_id:06d}.png"
        xyz_path = xyz_root / f"{scene_id:06d}" / f"{image_id:06d}_{instance_index:06d}-xyz.pkl"

        mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if mask_raw is None or depth_raw is None:
            errors.append(f"{prefix}: missing mask or depth")
            continue
        mask = mask_raw > 0
        mask_bbox = bbox_from_mask(mask)
        visible_pixels.append(int(mask.sum()))
        if mask_bbox is None:
            fully_occluded_count += 1
            if xyz_path.is_file():
                xyz_info = mmcv.load(str(xyz_path))
                if np.asarray(xyz_info["xyz_crop"]).shape != (1, 1, 3) or np.any(xyz_info["xyz_crop"]):
                    errors.append(f"{prefix}: fully occluded instance must have a zero 1x1 xyz crop")
            continue
        if not bbox_close(mask_bbox, info["bbox_visib"], tolerance=args.bbox_tolerance):
            errors.append(f"{prefix}: bbox_visib={info['bbox_visib']} mask_bbox={mask_bbox}")

        if expected_size is not None and (depth_raw.shape[1], depth_raw.shape[0]) != expected_size:
            errors.append(f"{prefix}: image size {(depth_raw.shape[1], depth_raw.shape[0])} != {expected_size}")

        R = np.asarray(annotation["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
        t_m = np.asarray(annotation["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
        ortho_error = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
        rotation_orthogonality.append(ortho_error)
        if ortho_error > 1e-3 or not math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-3):
            errors.append(f"{prefix}: invalid rotation ortho={ortho_error:.3g} det={np.linalg.det(R):.6f}")
        if t_m[2] <= 0:
            errors.append(f"{prefix}: non-positive depth translation z={t_m[2]:.6f}m")

        if not xyz_path.is_file():
            if args.require_complete_xyz:
                errors.append(f"{prefix}: missing {xyz_path}")
            continue

        xyz_info = mmcv.load(str(xyz_path))
        xyxy = [int(value) for value in xyz_info["xyxy"]]
        expected_xyxy = [mask_bbox[0], mask_bbox[1], mask_bbox[0] + mask_bbox[2] - 1, mask_bbox[1] + mask_bbox[3] - 1]
        if not bbox_close(xyxy, expected_xyxy, tolerance=args.bbox_tolerance):
            errors.append(f"{prefix}: xyz xyxy={xyxy} expected={expected_xyxy}")
            continue

        xyz_crop = np.asarray(xyz_info["xyz_crop"], dtype=np.float32)
        expected_shape = (mask_bbox[3], mask_bbox[2], 3)
        if xyz_crop.shape != expected_shape:
            errors.append(f"{prefix}: xyz shape={xyz_crop.shape} expected={expected_shape}")
            continue
        if not np.isfinite(xyz_crop).all():
            errors.append(f"{prefix}: xyz contains non-finite values")
            continue

        x1, y1, x2, y2 = xyxy
        crop_mask = mask[y1 : y2 + 1, x1 : x2 + 1]
        crop_depth_raw = depth_raw[y1 : y2 + 1, x1 : x2 + 1]
        if np.issubdtype(crop_depth_raw.dtype, np.integer):
            valid_depth = (crop_depth_raw > 0) & (crop_depth_raw < np.iinfo(crop_depth_raw.dtype).max)
        else:
            valid_depth = np.isfinite(crop_depth_raw) & (crop_depth_raw > 0)
        valid_mask = crop_mask & valid_depth
        invalid_visible_mask = crop_mask & ~valid_depth
        if np.any(xyz_crop[invalid_visible_mask] != 0):
            errors.append(f"{prefix}: invalid-depth silhouette pixels contain nonzero xyz")

        points_obj = xyz_crop[valid_mask]
        if len(points_obj) == 0:
            errors.append(f"{prefix}: xyz has no valid-depth visible points")
            continue
        nonzero = np.linalg.norm(points_obj, axis=1) > 1e-8
        retained_fraction = float(nonzero.mean())
        retained_xyz_fractions.append(retained_fraction)
        if retained_fraction < args.min_retained_visible_fraction:
            errors.append(
                f"{prefix}: only {retained_fraction:.3%} visible points remain after mesh-bound filtering "
                f"(< {args.min_retained_visible_fraction:.1%})"
            )

        nonzero_points = points_obj[nonzero]
        if len(nonzero_points):
            obj_id = int(annotation["obj_id"])
            model_min, model_max = model_bounds[obj_id]
            margin_m = args.mesh_bounds_margin_mm / 1000.0
            inside = np.all(
                (nonzero_points >= model_min - margin_m) & (nonzero_points <= model_max + margin_m),
                axis=1,
            )
            outside_fraction = float(1.0 - inside.mean())
            outside_fractions.append(outside_fraction)
            outside_by_object[obj_id].append(outside_fraction)
            if outside_fraction > args.max_outside_fraction:
                errors.append(
                    f"{prefix}: {outside_fraction:.3%} nonzero XYZ points lie outside model bounds"
                )

        depth_scale = float(camera.get("depth_scale", 1.0))
        observed_depth_m = crop_depth_raw[valid_mask][nonzero].astype(np.float64) * depth_scale / 1000.0
        points_cam = (R @ points_obj[nonzero].astype(np.float64).T).T + t_m.reshape(1, 3)
        if len(observed_depth_m):
            depth_error_mm = np.abs(points_cam[:, 2] - observed_depth_m) * 1000.0
            percentile_95 = float(np.percentile(depth_error_mm, 95))
            xyz_depth_errors_mm.append(percentile_95)
            if percentile_95 > args.max_xyz_depth_error_mm:
                errors.append(f"{prefix}: xyz/depth p95 error={percentile_95:.3f}mm")

    report = {
        "schema_version": 1,
        "dataset_root": str(root),
        "scene_count": len(scenes),
        "image_count": image_count,
        "selected_object_ids": sorted(obj_ids),
        "expected_xyz_annotations": len(annotations),
        "actual_xyz_files": actual_xyz_count,
        "checked_annotations": len(checks),
        "per_object_annotations": {str(key): value for key, value in per_object.items()},
        "camera_profile_mismatches": camera_mismatches,
        "xyz_depth_error_mm_p95_median": float(np.median(xyz_depth_errors_mm)) if xyz_depth_errors_mm else None,
        "xyz_depth_error_mm_p95_max": float(np.max(xyz_depth_errors_mm)) if xyz_depth_errors_mm else None,
        "rotation_orthogonality_max": float(np.max(rotation_orthogonality)) if rotation_orthogonality else None,
        "visible_pixels_median": float(np.median(visible_pixels)) if visible_pixels else None,
        "fully_occluded_checked": fully_occluded_count,
        "xyz_outside_mesh_fraction_median": float(np.median(outside_fractions)) if outside_fractions else None,
        "xyz_outside_mesh_fraction_max": float(np.max(outside_fractions)) if outside_fractions else None,
        "xyz_outside_mesh_fraction_by_object": {
            str(obj_id): {
                "median": float(np.median(values)) if values else None,
                "max": float(np.max(values)) if values else None,
            }
            for obj_id, values in outside_by_object.items()
        },
        "xyz_retained_visible_fraction_median": float(np.median(retained_xyz_fractions)) if retained_xyz_fractions else None,
        "xyz_retained_visible_fraction_min": float(np.min(retained_xyz_fractions)) if retained_xyz_fractions else None,
        "error_count": len(errors),
        "errors": errors[:200],
    }

    report_path = args.report or root.parent / f"{root.parent.name}_xyz_validation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "errors"}, indent=2))
    print(f"Report: {report_path}")
    if errors:
        print("First errors:")
        for error in errors[:20]:
            print(f"  - {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
