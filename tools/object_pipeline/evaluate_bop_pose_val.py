#!/usr/bin/env python3
"""Evaluate BOP CSV poses on a held-out synthetic split.

The script is dataset-agnostic apart from the object/model mapping arguments.
It reports BOP-style average recall for MSSD, MSPD and VSD, including missing
predictions as failures.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# Running this file directly sets sys.path[0] to tools/object_pipeline instead
# of the repository root. Add the root before importing the local lib package.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lib.pysixd import inout, misc, pose_error, renderer as renderer_factory


OBJECT_NAMES = {
    22: "orange",
    23: "toothbrush",
    24: "toothpaste",
    25: "egg_carton",
    26: "half_egg_carton",
    27: "apple",
    28: "lemon",
    29: "strawberry",
    30: "pear",
    31: "peach",
    32: "plum",
    33: "golf_ball",
}


def parse_ids(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def parse_scene_ids(value: str) -> list[int]:
    scene_ids = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = (int(item) for item in part.split("-", 1))
            scene_ids.extend(range(start, end + 1))
        else:
            scene_ids.append(int(part))
    return sorted(set(scene_ids))


def model_path_for_id(args, obj_id: int) -> Path:
    if obj_id == 22:
        root = Path(args.orange_models_dir)
    elif 23 <= obj_id <= 26:
        root = Path(args.extra_models_dir)
    elif 27 <= obj_id <= 33:
        root = Path(args.fruit_models_dir)
    else:
        root = Path(args.ycbv_models_dir)
    return root / f"obj_{obj_id:06d}.ply"


def load_models_info(args) -> dict[int, dict]:
    merged = {}
    for root in (
        args.ycbv_models_dir,
        args.orange_models_dir,
        args.extra_models_dir,
        args.fruit_models_dir,
    ):
        path = Path(root) / "models_info.json"
        if not path.exists():
            continue
        merged.update({int(key): value for key, value in json.loads(path.read_text()).items()})
    return merged


def load_model_points(path: Path, scale_to_m: float) -> np.ndarray:
    try:
        return inout.load_ply(str(path), vertex_scale=scale_to_m)["pts"].astype(np.float64)
    except ValueError as exc:
        if "Only triangular faces are supported" not in str(exc):
            raise
    import trimesh

    mesh = trimesh.load(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        if not mesh.geometry:
            raise ValueError(f"Mesh scene has no geometry: {path}") from exc
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    points = np.asarray(mesh.vertices, dtype=np.float64)
    if not len(points):
        raise ValueError(f"Mesh has no vertices: {path}")
    return points * scale_to_m


def renderer_model_path_mm(path: Path, obj_id: int, scale_to_mm: float) -> Path:
    """Return a triangular PLY in millimetres for the BOP depth renderer."""
    import trimesh

    stat = path.stat()
    cache_key = hashlib.sha1(
        f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{scale_to_mm}:ascii".encode()
    ).hexdigest()[:16]
    cache_dir = Path(".cache/bop_pose_metric_models")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"obj_{obj_id:06d}_{cache_key}_mm.ply"
    if cache_path.exists():
        return cache_path
    mesh = trimesh.load(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        if not mesh.geometry:
            raise ValueError(f"Mesh scene has no geometry: {path}")
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh) or mesh.faces.ndim != 2 or mesh.faces.shape[1] != 3:
        raise ValueError(f"Could not triangulate model: {path}")
    mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) * scale_to_mm
    cache_path.write_bytes(trimesh.exchange.ply.export_ply(mesh, encoding="ascii"))
    return cache_path


def load_predictions(path: Path) -> dict[tuple[int, int, int], dict]:
    predictions = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["scene_id"]), int(row["im_id"]), int(row["obj_id"]))
            score = float(row["score"])
            if key in predictions and predictions[key]["score"] >= score:
                continue
            predictions[key] = {
                "score": score,
                "R": np.fromstring(row["R"], sep=" ", dtype=np.float64).reshape(3, 3),
                "t_m": np.fromstring(row["t"], sep=" ", dtype=np.float64).reshape(3, 1) * 0.001,
            }
    return predictions


def symmetry_transforms_m(model_info: dict) -> list[dict]:
    syms = misc.get_symmetry_transformations(model_info, max_sym_disc_step=0.01)
    return [{"R": sym["R"], "t": np.asarray(sym["t"], dtype=np.float64) * 0.001} for sym in syms]


def create_depth_renderer(args, obj_ids: list[int], width: int, height: int, model_scale_to_mm: float):
    if args.renderer_type == "egl":
        from lib.egl_renderer.egl_renderer_v2 import EGLRenderer

        model_paths = [
            str(renderer_model_path_mm(model_path_for_id(args, obj_id), obj_id, model_scale_to_mm))
            for obj_id in obj_ids
        ]
        return EGLRenderer(
            model_paths=model_paths,
            model_ids=[obj_id - 1 for obj_id in obj_ids],
            width=width,
            height=height,
            robot="",
            vertex_scale=1.0,
            znear=0.01,
            zfar=10000.0,
            model_loadfn="pysixd",
            use_cache=False,
        )

    renderer = renderer_factory.create_renderer(width, height, args.renderer_type, mode="depth")
    for obj_id in obj_ids:
        source_path = model_path_for_id(args, obj_id)
        renderer.add_object(obj_id, str(renderer_model_path_mm(source_path, obj_id, model_scale_to_mm)))
    return renderer


def recall_from_error(error: float, thresholds: np.ndarray) -> float:
    if not np.isfinite(error):
        return 0.0
    return float(np.mean(error < thresholds))


def mean_or_zero(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def refine_translation_from_observed_depth(
    pred: dict,
    depth_mm: np.ndarray,
    K: np.ndarray,
    model_points_m: np.ndarray,
    bbox_visib_xywh: list[float],
) -> tuple[dict, dict]:
    """Estimate object-centre translation from observed depth and a visible bbox.

    This mirrors the lightweight RealSense translation correction used by the
    video pipeline. It deliberately preserves the predicted rotation. The GT
    visible bbox is used here to isolate pose quality from detector quality.
    """
    image_h, image_w = depth_mm.shape[:2]
    x, y, w, h = np.asarray(bbox_visib_xywh, dtype=np.float64).reshape(4)
    x1 = max(0, min(int(np.floor(x)), image_w - 1))
    y1 = max(0, min(int(np.floor(y)), image_h - 1))
    x2 = max(x1 + 1, min(int(np.ceil(x + w)), image_w))
    y2 = max(y1 + 1, min(int(np.ceil(y + h)), image_h))
    inset_x = int(round(0.10 * (x2 - x1)))
    inset_y = int(round(0.10 * (y2 - y1)))
    ix1, iy1 = x1 + inset_x, y1 + inset_y
    ix2, iy2 = x2 - inset_x, y2 - inset_y
    if ix2 <= ix1 or iy2 <= iy1:
        ix1, iy1, ix2, iy2 = x1, y1, x2, y2

    depth_m = depth_mm[iy1:iy2, ix1:ix2].astype(np.float64).reshape(-1) * 0.001
    depth_m = depth_m[
        np.isfinite(depth_m) & (depth_m > 0.10) & (depth_m < 5.0)
    ]
    diagnostics = {"accepted": False, "valid_pixels": int(depth_m.size)}
    if depth_m.size < 20:
        diagnostics["reason"] = "too_few_depth_pixels"
        return pred, diagnostics

    foreground_limit = float(np.quantile(depth_m, 0.30))
    foreground_depth = depth_m[depth_m <= foreground_limit]
    if foreground_depth.size < 10:
        diagnostics["reason"] = "too_few_foreground_pixels"
        return pred, diagnostics

    surface_z = float(np.median(foreground_depth))
    rotation = np.asarray(pred["R"], dtype=np.float64).reshape(3, 3)
    rotated_z = (np.asarray(model_points_m, dtype=np.float64) @ rotation.T)[:, 2]
    front_offset = float(np.quantile(rotated_z, 0.02))
    center_z = surface_z - front_offset
    if not np.isfinite(center_z) or center_z <= 0.10:
        diagnostics["reason"] = "invalid_center_depth"
        return pred, diagnostics

    u = x + 0.5 * w
    v = y + 0.5 * h
    ray = np.linalg.inv(K) @ np.array([u, v, 1.0], dtype=np.float64)
    ray /= ray[2]
    refined = dict(pred)
    refined["t_m"] = (ray * center_z).reshape(3, 1)
    diagnostics.update(
        {
            "accepted": True,
            "surface_z_m": surface_z,
            "center_z_m": center_z,
            "delta_mm": float(
                np.linalg.norm(refined["t_m"] - np.asarray(pred["t_m"]).reshape(3, 1))
                * 1000.0
            ),
        }
    )
    return refined, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        required=True,
        help="BOP result CSV written by GDRN evaluation, or GT for a metric self-test",
    )
    parser.add_argument("--dataset-root", default="datasets/BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr")
    parser.add_argument("--scene-ids", default="45-49")
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Evaluate only the first N images across the selected scenes; 0 uses all images.",
    )
    parser.add_argument("--obj-ids", default="22,23,24,25,26,27,28,29,30,31,32,33")
    parser.add_argument("--metrics", default="mssd,mspd,vsd")
    parser.add_argument(
        "--renderer-type", choices=("cpp", "python", "egl", "pyrender_osmesa"), default="cpp"
    )
    parser.add_argument("--vsd-delta-mm", type=float, default=15.0)
    parser.add_argument("--min-visib-fract", type=float, default=0.1)
    parser.add_argument("--min-visib-px", type=int, default=64)
    parser.add_argument(
        "--translation-refinement",
        choices=("off", "sensor-gt-bbox"),
        default="off",
        help=(
            "Optional RGB-D ablation. sensor-gt-bbox preserves predicted rotation and "
            "estimates translation from observed depth inside the GT visible bbox."
        ),
    )
    parser.add_argument("--max-model-points", type=int, default=0, help="0 keeps every mesh vertex")
    parser.add_argument(
        "--model-units",
        choices=("meters", "millimeters"),
        default="meters",
        help="Units used by the input PLY vertices. BOP translations/models_info remain millimetres.",
    )
    parser.add_argument("--ycbv-models-dir", default="datasets/BOP_DATASETS/ycbv/models")
    parser.add_argument("--orange-models-dir", default="datasets/BOP_DATASETS/ycbv_orange_centered/models")
    parser.add_argument("--extra-models-dir", default="datasets/BOP_DATASETS/ycbv_extra_objects/models")
    parser.add_argument("--fruit-models-dir", default="datasets/BOP_DATASETS/ycbv_fruit_objects/models")
    parser.add_argument("--output", default="output/pose_metrics/ycbv33_realsense_physics_val5k")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    use_ground_truth_predictions = args.predictions.upper() == "GT"
    prediction_path = Path(args.predictions)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_ids = parse_scene_ids(args.scene_ids)
    obj_ids = parse_ids(args.obj_ids)
    metrics = {item.strip().lower() for item in args.metrics.split(",") if item.strip()}
    unknown_metrics = metrics - {"mssd", "mspd", "vsd"}
    if unknown_metrics:
        raise ValueError(f"Unknown metrics: {sorted(unknown_metrics)}")

    predictions = {} if use_ground_truth_predictions else load_predictions(prediction_path)
    models_info = load_models_info(args)
    model_scale_to_m = 1.0 if args.model_units == "meters" else 0.001
    model_scale_to_mm = 1000.0 if args.model_units == "meters" else 1.0
    models = {}
    symmetries = {}
    diameters_m = {}
    for obj_id in obj_ids:
        model_path = model_path_for_id(args, obj_id)
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        if obj_id not in models_info:
            raise KeyError(f"No models_info entry for obj_id={obj_id}")
        points = load_model_points(model_path, model_scale_to_m)
        if args.max_model_points > 0 and len(points) > args.max_model_points:
            indices = np.linspace(0, len(points) - 1, args.max_model_points, dtype=np.int64)
            points = points[indices]
        models[obj_id] = points
        symmetries[obj_id] = symmetry_transforms_m(models_info[obj_id])
        diameters_m[obj_id] = float(models_info[obj_id]["diameter"]) * 0.001

    first_scene_camera = json.loads((dataset_root / f"{scene_ids[0]:06d}" / "scene_camera.json").read_text())
    first_key = next(iter(first_scene_camera))
    first_rgb = cv2.imread(str(dataset_root / f"{scene_ids[0]:06d}" / "rgb" / f"{int(first_key):06d}.jpg"))
    if first_rgb is None:
        raise FileNotFoundError("Could not load the first validation RGB image")
    height, width = first_rgb.shape[:2]
    depth_renderer = (
        create_depth_renderer(args, obj_ids, width, height, model_scale_to_mm) if "vsd" in metrics else None
    )
    needs_observed_depth = "vsd" in metrics or args.translation_refinement != "off"

    mssd_fractions = np.linspace(0.05, 0.50, 10)
    # BOP defines the MSPD threshold range as 5r..50r pixels, where
    # r = image_width / 640. This is unchanged for the 640 px renders used by
    # the current validation split, but keeps the evaluator correct elsewhere.
    mspd_thresholds = np.linspace(5.0, 50.0, 10) * (width / 640.0)
    vsd_taus = np.linspace(0.05, 0.50, 10)
    vsd_error_thresholds = np.linspace(0.05, 0.50, 10)
    rows = []
    counts = defaultdict(int)
    processed_images = 0
    per_object = defaultdict(lambda: defaultdict(list))
    per_object_diagnostics = defaultdict(lambda: defaultdict(list))

    for scene_id in tqdm(scene_ids, desc="scenes"):
        scene_dir = dataset_root / f"{scene_id:06d}"
        scene_gt = json.loads((scene_dir / "scene_gt.json").read_text())
        scene_info = json.loads((scene_dir / "scene_gt_info.json").read_text())
        scene_camera = json.loads((scene_dir / "scene_camera.json").read_text())

        for im_key in sorted(scene_gt, key=int):
            if args.max_images > 0 and processed_images >= args.max_images:
                break
            gt_list = scene_gt[im_key]
            processed_images += 1
            im_id = int(im_key)
            K = np.asarray(scene_camera[im_key]["cam_K"], dtype=np.float64).reshape(3, 3)
            depth_mm = None
            if needs_observed_depth:
                depth_raw = cv2.imread(str(scene_dir / "depth" / f"{im_id:06d}.png"), cv2.IMREAD_UNCHANGED)
                if depth_raw is None:
                    raise FileNotFoundError(scene_dir / "depth" / f"{im_id:06d}.png")
                depth_scale_mm = float(scene_camera[im_key].get("depth_scale", 1.0))
                depth_mm = depth_raw.astype(np.float64) * depth_scale_mm

            for gt_index, gt in enumerate(gt_list):
                obj_id = int(gt["obj_id"])
                if obj_id not in obj_ids:
                    continue
                info = scene_info[im_key][gt_index]
                if float(info.get("visib_fract", 1.0)) < args.min_visib_fract:
                    counts["skipped_low_visibility"] += 1
                    continue
                if int(info.get("px_count_visib", 0)) <= args.min_visib_px:
                    counts["skipped_tiny"] += 1
                    continue

                counts["targets"] += 1
                key = (scene_id, im_id, obj_id)
                R_gt = np.asarray(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
                t_gt_m = np.asarray(gt["cam_t_m2c"], dtype=np.float64).reshape(3, 1) * 0.001
                if use_ground_truth_predictions:
                    pred = {"score": 1.0, "R": R_gt.copy(), "t_m": t_gt_m.copy()}
                else:
                    pred = predictions.get(key)
                result = {
                    "scene_id": scene_id,
                    "im_id": im_id,
                    "obj_id": obj_id,
                    "object": OBJECT_NAMES.get(obj_id, f"obj_{obj_id:06d}"),
                    "missing": pred is None,
                }

                if pred is None:
                    counts["missing"] += 1
                    if "mssd" in metrics:
                        result["mssd_m"] = math.inf
                        result["mssd_ar"] = 0.0
                    if "mspd" in metrics:
                        result["mspd_px"] = math.inf
                        result["mspd_ar"] = 0.0
                    if "vsd" in metrics:
                        result["vsd_ar"] = 0.0
                else:
                    counts["predicted"] += 1
                    pred = {
                        "score": pred["score"],
                        "R": np.asarray(pred["R"], dtype=np.float64).copy(),
                        "t_m": np.asarray(pred["t_m"], dtype=np.float64).reshape(3, 1).copy(),
                    }
                    if args.translation_refinement == "sensor-gt-bbox":
                        pred, depth_diagnostics = refine_translation_from_observed_depth(
                            pred,
                            depth_mm,
                            K,
                            models[obj_id],
                            info["bbox_visib"],
                        )
                        result["depth_translation_accepted"] = depth_diagnostics["accepted"]
                        if depth_diagnostics["accepted"]:
                            counts["depth_translation_accepted"] += 1
                            result["depth_translation_delta_mm"] = depth_diagnostics["delta_mm"]
                        else:
                            counts["depth_translation_rejected"] += 1
                    if not np.isfinite(pred["R"]).all() or not np.isfinite(pred["t_m"]).all():
                        counts["nonfinite_pose"] += 1
                    depth_m = float(pred["t_m"][2, 0])
                    if depth_m <= 0.0:
                        counts["nonpositive_depth"] += 1
                    elif depth_m > 10.0:
                        # All GT depths in this dataset are close-range. Keep the
                        # pose as a metric failure, but expose the PnP outlier
                        # instead of hiding it inside an enormous mean error.
                        counts["depth_above_10m"] += 1
                    rotation_error_deg = pose_error.re_sym(
                        pred["R"], R_gt, symmetries[obj_id]
                    )
                    translation_error_m = pose_error.te_sym(
                        pred["t_m"], t_gt_m, R_gt, symmetries[obj_id]
                    )
                    result["rotation_error_deg"] = float(rotation_error_deg)
                    result["translation_error_mm"] = float(translation_error_m * 1000.0)
                    per_object_diagnostics[obj_id]["rotation_error_deg"].append(
                        float(rotation_error_deg)
                    )
                    per_object_diagnostics[obj_id]["translation_error_mm"].append(
                        float(translation_error_m * 1000.0)
                    )
                    if "mssd" in metrics:
                        error = pose_error.mssd(
                            pred["R"], pred["t_m"], R_gt, t_gt_m, models[obj_id], symmetries[obj_id]
                        )
                        result["mssd_m"] = float(error)
                        result["mssd_ar"] = recall_from_error(error, diameters_m[obj_id] * mssd_fractions)
                    if "mspd" in metrics:
                        error = pose_error.mspd(
                            pred["R"], pred["t_m"], R_gt, t_gt_m, K, models[obj_id], symmetries[obj_id]
                        )
                        result["mspd_px"] = float(error)
                        result["mspd_ar"] = recall_from_error(error, mspd_thresholds)
                    if "vsd" in metrics:
                        errors = pose_error.vsd(
                            pred["R"],
                            pred["t_m"] * 1000.0,
                            R_gt,
                            t_gt_m * 1000.0,
                            depth_mm,
                            K,
                            args.vsd_delta_mm,
                            vsd_taus,
                            True,
                            diameters_m[obj_id] * 1000.0,
                            depth_renderer,
                            obj_id,
                            cost_type="step",
                            renderer_type=(
                                "python" if args.renderer_type == "pyrender_osmesa" else args.renderer_type
                            ),
                        )
                        result["vsd_ar"] = float(
                            np.mean([error < threshold for error in errors for threshold in vsd_error_thresholds])
                        )

                for metric in metrics:
                    per_object[obj_id][metric].append(result[f"{metric}_ar"])
                rows.append(result)
        if args.max_images > 0 and processed_images >= args.max_images:
            break

    per_object_rows = []
    for obj_id in obj_ids:
        row = {
            "obj_id": obj_id,
            "object": OBJECT_NAMES.get(obj_id, f"obj_{obj_id:06d}"),
            "targets": len(next(iter(per_object[obj_id].values()), [])),
        }
        for metric in sorted(metrics):
            row[f"{metric}_ar"] = mean_or_zero(per_object[obj_id][metric])
        row["bop_ar"] = mean_or_zero([row[f"{metric}_ar"] for metric in sorted(metrics)])
        rotation_errors = per_object_diagnostics[obj_id]["rotation_error_deg"]
        translation_errors = per_object_diagnostics[obj_id]["translation_error_mm"]
        row["median_rotation_error_deg"] = float(np.median(rotation_errors)) if rotation_errors else 0.0
        row["median_translation_error_mm"] = (
            float(np.median(translation_errors)) if translation_errors else 0.0
        )
        per_object_rows.append(row)

    summary = {
        "predictions": str(prediction_path),
        "dataset_root": str(dataset_root),
        "scene_ids": scene_ids,
        "processed_images": processed_images,
        "metrics": sorted(metrics),
        "targets": counts["targets"],
        "predicted": counts["predicted"],
        "missing": counts["missing"],
        "nonfinite_pose": counts["nonfinite_pose"],
        "nonpositive_depth": counts["nonpositive_depth"],
        "depth_above_10m": counts["depth_above_10m"],
        "translation_refinement": args.translation_refinement,
        "depth_translation_accepted": counts["depth_translation_accepted"],
        "depth_translation_rejected": counts["depth_translation_rejected"],
        "skipped_low_visibility": counts["skipped_low_visibility"],
        "skipped_tiny": counts["skipped_tiny"],
        "protocol": {
            "type": "custom held-out synthetic subset",
            "min_visib_fract": args.min_visib_fract,
            "min_visib_px": args.min_visib_px,
            "mspd_image_width_scale": width / 640.0,
        },
        "aggregation": "micro average over all evaluated targets (official BOP-style)",
        "per_object": per_object_rows,
    }
    for metric in sorted(metrics):
        summary[f"{metric}_ar"] = mean_or_zero(
            [value for obj in per_object.values() for value in obj[metric]]
        )
        summary[f"{metric}_macro_ar"] = mean_or_zero(
            [row[f"{metric}_ar"] for row in per_object_rows]
        )
    summary["bop_ar"] = mean_or_zero([summary[f"{metric}_ar"] for metric in sorted(metrics)])
    summary["bop_macro_ar"] = mean_or_zero(
        [summary[f"{metric}_macro_ar"] for metric in sorted(metrics)]
    )

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output_dir / "per_object.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_object_rows[0]))
        writer.writeheader()
        writer.writerows(per_object_rows)
    with (output_dir / "per_instance.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    markdown = [
        "# BOP Pose Metrics - Custom Held-out Synthetic Subset",
        "",
        f"- Targets: {summary['targets']}",
        f"- Predictions present: {summary['predicted']}",
        f"- Missing predictions: {summary['missing']}",
        f"- Non-positive depth predictions: {summary['nonpositive_depth']}",
        f"- Depth predictions above 10 m: {summary['depth_above_10m']}",
        "- Primary aggregation: micro average over all evaluated targets (official BOP-style)",
        "- Per-object and macro averages are retained as diagnostics",
    ]
    for metric in sorted(metrics):
        markdown.append(
            f"- {metric.upper()} AR: {summary[f'{metric}_ar']:.4f} "
            f"(macro diagnostic: {summary[f'{metric}_macro_ar']:.4f})"
        )
    markdown.append(f"- Mean BOP AR: {summary['bop_ar']:.4f}")
    markdown.extend(
        [
            "",
            "| ID | Object | Targets | "
            + " | ".join(m.upper() for m in sorted(metrics))
            + " | Mean | Rot. median (deg) | Trans. median (mm) |",
            "|---:|---|---:|" + "---:|" * (len(metrics) + 3),
        ]
    )
    for row in per_object_rows:
        values = " | ".join(f"{row[f'{metric}_ar']:.4f}" for metric in sorted(metrics))
        markdown.append(
            f"| {row['obj_id']} | {row['object']} | {row['targets']} | {values} | "
            f"{row['bop_ar']:.4f} | {row['median_rotation_error_deg']:.2f} | "
            f"{row['median_translation_error_mm']:.2f} |"
        )
    (output_dir / "summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")

    print(json.dumps({key: value for key, value in summary.items() if key != "per_object"}, indent=2))
    print(f"wrote: {output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
