#!/usr/bin/env python3
"""Quality gates for the 33-object, three-domain BOP render."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


YCBV_K = np.array(
    [[1066.778, 0.0, 312.9869], [0.0, 1067.487, 241.3109], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
DOMAIN_LIMITS = {
    "author": {
        "width": 640, "height": 480, "min_side": 24, "min_useful": 4,
        "max_below_minimum_fraction": 0.01, "p10_area": 500, "median_area": 2500,
    },
    "lab_ycbv": {
        "width": 640, "height": 480, "min_side": 22, "min_useful": 3,
        "max_below_minimum_fraction": 0.01, "p10_area": 400, "median_area": 2000,
    },
    "lab_realsense": {
        "width": 640, "height": 360, "min_side": 18, "min_useful": 3,
        "max_below_minimum_fraction": 0.01, "p10_area": 256, "median_area": 1200,
    },
}


def load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def expected_realsense_k(profile_path: Path) -> np.ndarray:
    profile = load_json(profile_path)["render_color"]
    return np.asarray(profile["K"], dtype=np.float64).reshape(3, 3)


def infer_domain(scene_id: int, manifest: dict | None) -> str:
    if manifest:
        for name, description in manifest["domains"].items():
            scenes = description["train_scenes"] + description["validation_scenes"]
            if scene_id in scenes:
                return name
    if scene_id < 30 or 45 <= scene_id < 48:
        return "author"
    if 30 <= scene_id < 40 or scene_id == 48:
        return "lab_ycbv"
    return "lab_realsense"


def quantiles(values):
    if not values:
        return {"p10": 0.0, "median": 0.0, "p90": 0.0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "p10": round(float(np.quantile(array, 0.10)), 2),
        "median": round(float(np.median(array)), 2),
        "p90": round(float(np.quantile(array, 0.90)), 2),
    }


def inspect_scene(scene: Path, domain: str, realsense_k: np.ndarray, depth_stride: int, expected_frames: int):
    limits = DOMAIN_LIMITS[domain]
    gt = load_json(scene / "scene_gt.json")
    info = load_json(scene / "scene_gt_info.json")
    cameras = load_json(scene / "scene_camera.json")
    errors = []
    areas = []
    class_counts = Counter()
    useful_per_frame = []
    below_minimum_frames = []
    zero_useful_frames = []
    invalid_boxes = 0
    camera_mismatches = 0
    depth_failures = 0
    expected_k = realsense_k if domain == "lab_realsense" else YCBV_K
    image_keys = sorted(gt, key=int)

    if set(gt) != set(info) or set(gt) != set(cameras):
        errors.append("scene_gt, scene_gt_info and scene_camera keys differ")

    rgb_files = list((scene / "rgb").glob("*.jpg"))
    depth_files = list((scene / "depth").glob("*.png"))
    if len(rgb_files) != len(image_keys) or len(depth_files) != len(image_keys):
        errors.append(f"metadata/rgb/depth counts={len(image_keys)}/{len(rgb_files)}/{len(depth_files)}")

    if image_keys:
        rgb = cv2.imread(str(scene / "rgb" / f"{int(image_keys[0]):06d}.jpg"), cv2.IMREAD_COLOR)
        if rgb is None or rgb.shape[:2] != (limits["height"], limits["width"]):
            shape = None if rgb is None else rgb.shape[:2]
            errors.append(f"RGB shape {shape} != {(limits['height'], limits['width'])}")

    for frame_index, key in enumerate(image_keys):
        K = np.asarray(cameras[key]["cam_K"], dtype=np.float64).reshape(3, 3)
        if not np.allclose(K, expected_k, atol=1e-3, rtol=1e-6):
            camera_mismatches += 1

        instances = gt[key]
        frame_info = info[key]
        if len(instances) != len(frame_info):
            errors.append(f"frame {key}: GT/info instance counts differ")
            continue
        useful = 0
        for annotation, visibility in zip(instances, frame_info):
            x, y, width, height = visibility.get("bbox_visib", [-1, -1, 0, 0])
            visible_fraction = float(visibility.get("visib_fract", 0.0))
            if width <= 0 or height <= 0 or visible_fraction <= 0.0:
                continue
            valid = (
                x >= 0
                and y >= 0
                and x + width <= limits["width"] + 1
                and y + height <= limits["height"] + 1
            )
            if not valid:
                invalid_boxes += 1
                continue
            if width >= limits["min_side"] and height >= limits["min_side"] and visible_fraction >= 0.05:
                area = float(width * height)
                areas.append(area)
                class_counts[int(annotation["obj_id"])] += 1
                useful += 1
        useful_per_frame.append(useful)
        if useful < limits["min_useful"]:
            below_minimum_frames.append(int(key))
        if useful == 0:
            zero_useful_frames.append(int(key))

        if frame_index % max(depth_stride, 1) == 0:
            depth = cv2.imread(str(scene / "depth" / f"{int(key):06d}.png"), cv2.IMREAD_UNCHANGED)
            if depth is None or depth.shape[:2] != (limits["height"], limits["width"]) or np.count_nonzero(depth) < 64:
                depth_failures += 1

    stats = {
        "scene_id": int(scene.name),
        "domain": domain,
        "frames": len(image_keys),
        "useful_annotations": len(areas),
        "useful_per_frame": quantiles(useful_per_frame),
        "bbox_area": quantiles(areas),
        "class_counts": {str(key): value for key, value in sorted(class_counts.items())},
        "frames_below_minimum": len(below_minimum_frames),
        "maximum_frames_below_minimum": int(
            len(image_keys) * limits["max_below_minimum_fraction"]
        ),
        "zero_useful_frames": len(zero_useful_frames),
        "example_bad_frames": below_minimum_frames[:20],
        "invalid_boxes": invalid_boxes,
        "camera_mismatches": camera_mismatches,
        "depth_failures": depth_failures,
    }

    if len(image_keys) != expected_frames:
        errors.append(f"frame count {len(image_keys)} != {expected_frames}")
    maximum_below_minimum = stats["maximum_frames_below_minimum"]
    if zero_useful_frames:
        errors.append(f"{len(zero_useful_frames)} frames have no useful visible object")
    if len(below_minimum_frames) > maximum_below_minimum:
        errors.append(
            f"{len(below_minimum_frames)} frames have fewer than {limits['min_useful']} useful objects "
            f"(maximum allowed: {maximum_below_minimum})"
        )
    area_stats = stats["bbox_area"]
    if area_stats["p10"] < limits["p10_area"]:
        errors.append(f"bbox p10 area {area_stats['p10']} < {limits['p10_area']}")
    if area_stats["median"] < limits["median_area"]:
        errors.append(f"bbox median area {area_stats['median']} < {limits['median_area']}")
    if invalid_boxes:
        errors.append(f"invalid visible boxes: {invalid_boxes}")
    if camera_mismatches:
        errors.append(f"camera mismatches: {camera_mismatches}")
    if depth_failures:
        errors.append(f"invalid sampled depth frames: {depth_failures}")
    stats["errors"] = errors
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--scene-id", type=int)
    parser.add_argument("--domain", choices=tuple(DOMAIN_LIMITS))
    parser.add_argument("--camera-profile", type=Path, default=Path("configs/camera/camera_profile_realsense_lab.json"))
    parser.add_argument("--depth-stride", type=int, default=100)
    parser.add_argument("--expected-frames", type=int, default=1000)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    manifest = load_json(args.manifest) if args.manifest else None
    if args.scene_id is not None:
        scenes = [args.dataset_root / f"{args.scene_id:06d}"]
    else:
        scenes = sorted(path for path in args.dataset_root.iterdir() if path.is_dir() and path.name.isdigit())
    realsense_k = expected_realsense_k(args.camera_profile)
    reports = []
    errors = []
    aggregate_counts = defaultdict(Counter)

    for scene in scenes:
        if not scene.is_dir():
            errors.append(f"missing scene {scene}")
            continue
        domain = args.domain or infer_domain(int(scene.name), manifest)
        report = inspect_scene(scene, domain, realsense_k, args.depth_stride, args.expected_frames)
        reports.append(report)
        errors.extend(f"scene {scene.name}: {message}" for message in report["errors"])
        aggregate_counts[domain].update({int(k): v for k, v in report["class_counts"].items()})

    if args.scene_id is None:
        expected_scenes = 50 if manifest else len(scenes)
        if len(scenes) != expected_scenes:
            errors.append(f"scene count {len(scenes)} != {expected_scenes}")
        for domain, counts in aggregate_counts.items():
            missing = [obj_id for obj_id in range(1, 34) if counts[obj_id] == 0]
            if missing and domain == "author":
                errors.append(f"domain {domain} has no useful annotations for classes {missing}")

    document = {
        "dataset_root": str(args.dataset_root.resolve()),
        "scene_count": len(reports),
        "domains": {domain: {str(k): v for k, v in sorted(counts.items())} for domain, counts in aggregate_counts.items()},
        "scenes": reports,
        "errors": errors,
        "passed": not errors,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    if not args.quiet or errors:
        print(json.dumps(document, indent=2))
    if errors:
        raise SystemExit(1)
    if not args.quiet:
        print("Render validation passed.")


if __name__ == "__main__":
    main()
