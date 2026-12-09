"""Run 30-class YOLOX with YCBV21, orange, extra objects, and fruit single-object GDRN models."""

import argparse
import json
import os
import os.path as osp
import sys
import time

import cv2
import numpy as np
import torch

ROOT_DIR = osp.abspath(osp.join(osp.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.gdrn_modeling.demo.predictor_gdrn import GdrnPredictor
from core.gdrn_modeling.demo.predictor_yolo import YoloPredictor
from video_inference import (
    build_mesh_vertex_cache,
    compute_points_bbox,
    compute_track_match_score,
    detection_to_candidate,
    draw_pose_hull,
    ensure_bag_has_frames,
    filter_pose_results,
    filter_yolo_outputs,
    get_display_tracks,
    project_pose_points,
    run_yolo_inference,
    start_realsense_pipeline,
    update_tracks,
)

ORANGE_OBJ_ID = 22
ORANGE_CLS_ID = ORANGE_OBJ_ID - 1

CUSTOM_OBJS = {
    23: "toothbrush",
    24: "toothpaste",
    25: "egg_carton",
    26: "half_egg_carton",
    27: "apple",
    28: "lemon",
    29: "strawberry",
    30: "pear",
}
CUSTOM_CONFIG_NAMES = {
    23: "102_toothbrush.py",
    24: "103_toothpaste.py",
    25: "100_egg_carton.py",
    26: "100_half_egg_carton.py",
    27: "027_apple.py",
    28: "028_lemon.py",
    29: "029_strawberry.py",
    30: "030_pear.py",
}
CUSTOM_OUTPUT_NAMES = {obj_id: config_name[:-3] for obj_id, config_name in CUSTOM_CONFIG_NAMES.items()}
FRUIT_OBJ_IDS = {27, 28, 29, 30}

YCBV21_OBJS = {
    1: "master_chef_can",
    2: "cracker_box",
    3: "sugar_box",
    4: "tomato_soup_can",
    5: "mustard_bottle",
    6: "tuna_fish_can",
    7: "pudding_box",
    8: "gelatin_box",
    9: "potted_meat_can",
    10: "banana",
    11: "pitcher_base",
    12: "bleach_cleanser",
    13: "bowl",
    14: "mug",
    15: "power_drill",
    16: "wood_block",
    17: "scissors",
    18: "large_marker",
    19: "large_clamp",
    20: "extra_large_clamp",
    21: "foam_brick",
}


def parse_args():
    parser = argparse.ArgumentParser("Smoothed convex-hull pose visualization for the 30-class pipeline")
    parser.add_argument("--bag", default=osp.join(ROOT_DIR, "my_test_scene/rosbags/20260304_161322.bag"))
    parser.add_argument(
        "--yolo-config",
        default=osp.join(
            ROOT_DIR,
            "configs/yolox/bop_pbr/"
            "yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_orange_extra_fruit_30_pose_safe_50000_pbr_safe_bs32.py",
        ),
    )
    parser.add_argument(
        "--yolo-ckpt",
        default=osp.join(
            ROOT_DIR,
            "output/yolox/bop_pbr/"
            "yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_orange_extra_fruit_30_pose_safe_50000_pbr_safe_bs32/model_final.pth",
        ),
    )
    parser.add_argument(
        "--ycbv-gdrn-config",
        default=osp.join(
            ROOT_DIR,
            "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py",
        ),
    )
    parser.add_argument(
        "--ycbv-gdrn-ckpt",
        default=osp.join(
            ROOT_DIR,
            "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth",
        ),
    )
    parser.add_argument("--ycbv-models-dir", default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv/models"))
    parser.add_argument(
        "--orange-gdrn-config",
        default=osp.join(
            ROOT_DIR,
            "configs/gdrn/ycbvOrangePbrSO/"
            "convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_orange/017_orange_centered_pose_safe_50000.py",
        ),
    )
    parser.add_argument(
        "--orange-gdrn-ckpt",
        default=osp.join(
            ROOT_DIR,
            "output/gdrn/ycbvOrangePbrSO/"
            "convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_orange/017_orange_centered_pose_safe_50000/model_final.pth",
        ),
    )
    parser.add_argument("--orange-models-dir", default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv_orange_centered/models"))
    parser.add_argument("--extra-models-dir", default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv_extra_objects_lod/models"))
    parser.add_argument("--fruit-models-dir", default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv_fruit_objects/models"))
    parser.add_argument(
        "--extra-config-root",
        default=osp.join(ROOT_DIR, "configs/gdrn/ycbvExtraPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_extra"),
    )
    parser.add_argument(
        "--fruit-config-root",
        default=osp.join(ROOT_DIR, "configs/gdrn/ycbvFruitPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_fruit"),
    )
    parser.add_argument(
        "--extra-output-root",
        default=osp.join(ROOT_DIR, "output/gdrn/ycbvExtraPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_extra"),
    )
    parser.add_argument(
        "--fruit-output-root",
        default=osp.join(ROOT_DIR, "output/gdrn/ycbvFruitPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_fruit"),
    )
    parser.add_argument(
        "--extra-train-root",
        default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv_orange_extra_26_lod_50000/train_pbr"),
        help="Rendered train_pbr root used to estimate generic bbox priors for the extra objects.",
    )
    parser.add_argument(
        "--fruit-train-root",
        default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv_orange_extra_fruit_30_pose_safe_50000/train_pbr"),
        help="Rendered train_pbr root used to estimate generic bbox priors for fruit objects.",
    )
    parser.add_argument("--extra-use-pnp", action="store_true")
    parser.add_argument("--extra-obj-ids", default="23,24,25,26,27,28,29,30", help="Comma-separated custom object IDs to load.")
    parser.add_argument("--new-objects-only", action="store_true", help="Skip YCBV21 and orange GDRN models to reduce VRAM usage.")
    parser.add_argument("--save-video", default=osp.join(ROOT_DIR, "output/full_pipeline_30objects_smoothed_hulls.mp4"))
    parser.add_argument("--save-frames-dir", default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--det-score-thr", type=float, default=0.65)
    parser.add_argument("--det-nms-thr", type=float, default=0.45)
    parser.add_argument("--min-box-size", type=float, default=10.0)
    parser.add_argument("--max-dets-per-class", type=int, default=1)
    parser.add_argument("--det-class-agnostic-nms", action="store_true")
    parser.add_argument("--det-keep-single-instance", action="store_true")
    parser.add_argument("--ycbv-use-pnp", action="store_true", help="Use PnP from predicted XYZ for the original 21 YCBV objects.")
    parser.add_argument("--orange-use-pnp", action="store_true")
    parser.add_argument("--keep-bad-orange-pose", action="store_true", help="Draw orange pose even if it fails the pose-vs-detection filters.")
    parser.add_argument("--hull-thickness", type=int, default=4)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument(
        "--table-roi",
        default=None,
        help="Table ROI as x1,y1,x2,y2 in pixel coordinates. By default YOLO runs on the full frame and detections outside this box are ignored.",
    )
    parser.add_argument(
        "--table-roi-norm",
        default=None,
        help="Inference ROI as normalized x1,y1,x2,y2 in [0,1], relative to the full frame.",
    )
    parser.add_argument(
        "--packbot-table-roi",
        action="store_true",
        help="Use the hardcoded table ROI for the packbot tabletop bags to suppress floor/robot false positives.",
    )
    parser.add_argument(
        "--table-roi-mode",
        default="filter",
        choices=("filter", "crop"),
        help="filter keeps full-frame YOLO detections whose centers are inside the ROI; crop runs YOLO only on the ROI crop.",
    )

    parser.add_argument("--max-pose-box-growth", type=float, default=0.30)
    parser.add_argument("--max-pose-center-offset", type=float, default=0.25)
    parser.add_argument("--min-pose-bbox-iou", type=float, default=0.10)
    parser.add_argument(
        "--extra-max-pose-box-growth",
        type=float,
        default=None,
        help="Optional pose-vs-detection growth threshold override for extra objects only.",
    )
    parser.add_argument(
        "--extra-max-pose-center-offset",
        type=float,
        default=None,
        help="Optional pose-vs-detection center-offset override for extra objects only.",
    )
    parser.add_argument(
        "--extra-min-pose-bbox-iou",
        type=float,
        default=None,
        help="Optional pose-vs-detection IoU threshold override for extra objects only.",
    )
    parser.add_argument(
        "--keep-bad-extra-pose",
        action="store_true",
        help="Draw extra-object poses even if they fail the pose-vs-detection filters; useful for debugging weak single-object pose models.",
    )
    parser.add_argument("--extra-max-input-dets", type=int, default=5)
    parser.add_argument("--extra-prior-weight", type=float, default=0.35)
    parser.add_argument("--extra-track-score-weight", type=float, default=0.75)
    parser.add_argument("--disable-extra-priors", action="store_true")
    parser.add_argument("--track-min-iou", type=float, default=0.10)
    parser.add_argument("--track-max-center-dist", type=float, default=0.35)
    parser.add_argument("--track-max-missed", type=int, default=3)
    parser.add_argument("--track-min-hits", type=int, default=2)
    parser.add_argument("--track-hold-frames", type=int, default=2)
    parser.add_argument(
        "--strict-table-tracking",
        action="store_true",
        help="Use stricter track-confirmation defaults to suppress short false-positive bursts on tabletop videos.",
    )
    parser.add_argument("--translation-ema-alpha", type=float, default=0.35)
    parser.add_argument("--rotation-slerp-alpha", type=float, default=0.35)
    parser.add_argument("--static-translation-thr", type=float, default=0.005)
    parser.add_argument("--static-rotation-thr-deg", type=float, default=3.0)
    parser.add_argument("--mug-obj-id", type=int, default=14)
    parser.add_argument("--mug-symmetry-axis", default="y", choices=("x", "y", "z"))
    parser.add_argument("--mug-symmetry-samples", type=int, default=72)
    parser.add_argument("--mug-rotation-jump-thr-deg", type=float, default=35.0)
    parser.add_argument("--mug-translation-jump-thr", type=float, default=0.03)
    parser.add_argument("--mug-translation-ema-alpha", type=float, default=0.20)
    parser.add_argument("--mug-rotation-slerp-alpha", type=float, default=0.18)
    parser.add_argument("--mug-static-translation-thr", type=float, default=0.006)
    parser.add_argument("--mug-static-rotation-thr-deg", type=float, default=8.0)
    parser.add_argument("--mug-static-min-updates", type=int, default=5)
    parser.add_argument("--mug-static-freeze-max-jump-deg", type=float, default=12.0)
    parser.add_argument("--mug-rotation-confirmation-frames", type=int, default=3)
    parser.add_argument("--mug-confirmation-angle-thr-deg", type=float, default=10.0)
    parser.add_argument("--orange-obj-id", type=int, default=ORANGE_OBJ_ID)
    parser.add_argument("--orange-translation-ema-alpha", type=float, default=0.12)
    parser.add_argument("--orange-rotation-slerp-alpha", type=float, default=0.05)
    parser.add_argument(
        "--orange-freeze-rotation",
        action="store_true",
        help="Keep orange orientation stable after tracking starts; useful because the orange is visually near-symmetric.",
    )
    parser.add_argument(
        "--orange-pose-from-bbox",
        action="store_true",
        help="For the near-spherical orange, estimate translation from the detector bbox and mesh diameter for a more stable visual hull.",
    )
    return parser.parse_args()


def get_custom_paths(args, obj_id):
    if int(obj_id) in FRUIT_OBJ_IDS:
        return args.fruit_config_root, args.fruit_output_root, args.fruit_models_dir, args.fruit_train_root
    return args.extra_config_root, args.extra_output_root, args.extra_models_dir, args.extra_train_root


def _parse_roi_csv(raw_value):
    values = [float(v.strip()) for v in str(raw_value).split(",") if v.strip()]
    if len(values) != 4:
        raise ValueError(f"ROI must have 4 comma-separated values, got: {raw_value}")
    return values


def resolve_table_roi(args, image_w, image_h):
    roi = None
    if args.packbot_table_roi:
        roi = [0.29, 0.21, 0.85, 0.92]
        is_norm = True
    elif args.table_roi_norm:
        roi = _parse_roi_csv(args.table_roi_norm)
        is_norm = True
    elif args.table_roi:
        roi = _parse_roi_csv(args.table_roi)
        is_norm = False
    else:
        return None

    if is_norm:
        x1 = int(round(roi[0] * image_w))
        y1 = int(round(roi[1] * image_h))
        x2 = int(round(roi[2] * image_w))
        y2 = int(round(roi[3] * image_h))
    else:
        x1, y1, x2, y2 = [int(round(v)) for v in roi]

    x1 = max(0, min(x1, image_w - 1))
    y1 = max(0, min(y1, image_h - 1))
    x2 = max(x1 + 1, min(x2, image_w))
    y2 = max(y1 + 1, min(y2, image_h))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid table ROI after clipping: {(x1, y1, x2, y2)}")
    return (x1, y1, x2, y2)


def crop_image_for_table_roi(image, roi_xyxy):
    if roi_xyxy is None:
        return image
    x1, y1, x2, y2 = roi_xyxy
    return image[y1:y2, x1:x2]


def remap_detections_from_roi(det_out, roi_xyxy):
    if roi_xyxy is None or det_out is None or not det_out or det_out[0] is None:
        return det_out
    x1, y1, _, _ = roi_xyxy
    remapped = []
    for dets in det_out:
        if dets is None:
            remapped.append(None)
            continue
        shifted = dets.detach().clone()
        shifted[:, [0, 2]] += float(x1)
        shifted[:, [1, 3]] += float(y1)
        remapped.append(shifted)
    return remapped


def filter_detections_by_roi(det_out, roi_xyxy):
    if roi_xyxy is None or det_out is None or not det_out:
        return det_out
    x1, y1, x2, y2 = [float(v) for v in roi_xyxy]
    filtered = []
    for dets in det_out:
        if dets is None:
            filtered.append(None)
            continue
        centers_x = 0.5 * (dets[:, 0] + dets[:, 2])
        centers_y = 0.5 * (dets[:, 1] + dets[:, 3])
        keep = (centers_x >= x1) & (centers_x <= x2) & (centers_y >= y1) & (centers_y <= y2)
        kept = dets[keep]
        filtered.append(kept if kept.numel() else None)
    return filtered


def apply_strict_table_tracking_defaults(args):
    if not args.strict_table_tracking:
        return
    args.track_min_hits = max(int(args.track_min_hits), 3)
    args.track_hold_frames = max(int(args.track_hold_frames), 2)
    args.track_max_missed = max(int(args.track_max_missed), int(args.track_hold_frames))
    args.max_dets_per_class = 1 if int(args.max_dets_per_class) <= 0 else min(int(args.max_dets_per_class), 1)
    args.det_keep_single_instance = True


def validate_paths(args):
    names = (
        "bag",
        "yolo_config",
        "yolo_ckpt",
        "ycbv_gdrn_config",
        "ycbv_gdrn_ckpt",
        "ycbv_models_dir",
        "orange_gdrn_config",
        "orange_gdrn_ckpt",
        "orange_models_dir",
        "extra_models_dir",
        "extra_config_root",
        "extra_output_root",
        "fruit_models_dir",
        "fruit_config_root",
        "fruit_output_root",
    )
    for name in names:
        path = getattr(args, name)
        if not osp.exists(path):
            raise FileNotFoundError(f"--{name.replace('_', '-')} not found: {path}")
    selected_extra_ids = [int(value) for value in args.extra_obj_ids.split(",") if value.strip()]
    unknown_ids = sorted(set(selected_extra_ids) - set(CUSTOM_OBJS))
    if unknown_ids:
        raise ValueError(f"Unknown --extra-obj-ids: {unknown_ids}")
    for obj_id in selected_extra_ids:
        config_root, output_root, models_dir, train_root = get_custom_paths(args, obj_id)
        config_path = osp.join(config_root, CUSTOM_CONFIG_NAMES[obj_id])
        checkpoint_path = osp.join(output_root, CUSTOM_OUTPUT_NAMES[obj_id], "model_final.pth")
        if not osp.exists(config_path):
            raise FileNotFoundError(f"Custom GDRN config not found for obj_id={obj_id}: {config_path}")
        if not osp.exists(checkpoint_path):
            raise FileNotFoundError(f"Custom GDRN checkpoint not found for obj_id={obj_id}: {checkpoint_path}")
        if not osp.exists(models_dir):
            raise FileNotFoundError(f"Custom models dir not found for obj_id={obj_id}: {models_dir}")


def empty_filter_stats():
    return {
        "num_pose_candidates": 0,
        "num_pose_kept": 0,
        "rejected_missing_mesh": 0,
        "rejected_invalid_projection": 0,
        "rejected_growth": 0,
        "rejected_center": 0,
        "rejected_iou": 0,
    }


def empty_tracking_metrics():
    metrics = {
        "created_tracks": 0,
        "dropped_tracks": 0,
        "matched_updates": 0,
        "mug_symmetry_corrections": 0,
        "mug_rotation_freezes": 0,
        "mug_rotation_unlocks": 0,
    }
    for prefix in ("all", "static", "motion"):
        metrics[f"{prefix}_count"] = 0
        metrics[f"{prefix}_raw_translation_jump_sum"] = 0.0
        metrics[f"{prefix}_smooth_translation_jump_sum"] = 0.0
        metrics[f"{prefix}_raw_rotation_jump_deg_sum"] = 0.0
        metrics[f"{prefix}_smooth_rotation_jump_deg_sum"] = 0.0
    return metrics


def add_stats(total, cur):
    for key, value in cur.items():
        total[key] += int(value)


def _robust_log_stats(values):
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    median = float(np.median(arr))
    q25 = float(np.quantile(arr, 0.25))
    q75 = float(np.quantile(arr, 0.75))
    scale = max(q75 - q25, 0.15)
    return {"median": median, "scale": scale}


def load_extra_detection_priors(train_root, obj_ids, image_hw):
    priors = {}
    if not train_root or not osp.isdir(train_root):
        return priors

    obj_ids = [int(obj_id) for obj_id in obj_ids]
    image_h, image_w = int(image_hw[0]), int(image_hw[1])
    aspect_logs = {obj_id: [] for obj_id in obj_ids}
    area_logs = {obj_id: [] for obj_id in obj_ids}

    scene_dirs = sorted(
        scene_dir for scene_dir in os.listdir(train_root)
        if osp.isdir(osp.join(train_root, scene_dir))
    )
    for scene_dir in scene_dirs:
        scene_root = osp.join(train_root, scene_dir)
        gt_path = osp.join(scene_root, "scene_gt.json")
        info_path = osp.join(scene_root, "scene_gt_info.json")
        if not (osp.exists(gt_path) and osp.exists(info_path)):
            continue
        with open(gt_path, 'r') as f:
            gt_dict = json.load(f)
        with open(info_path, 'r') as f:
            info_dict = json.load(f)

        for im_id, gt_annos in gt_dict.items():
            info_annos = info_dict.get(im_id, [])
            for gt_anno, info_anno in zip(gt_annos, info_annos):
                obj_id = int(gt_anno.get("obj_id", -1))
                if obj_id not in aspect_logs:
                    continue
                bbox = info_anno.get("bbox_visib") or info_anno.get("bbox_obj")
                if bbox is None or len(bbox) != 4:
                    continue
                w = max(float(bbox[2]), 1.0)
                h = max(float(bbox[3]), 1.0)
                area_frac = max((w * h) / float(max(image_w * image_h, 1)), 1e-8)
                aspect_logs[obj_id].append(float(np.log(w / h)))
                area_logs[obj_id].append(float(np.log(area_frac)))

    for obj_id in obj_ids:
        aspect_stats = _robust_log_stats(aspect_logs[obj_id])
        area_stats = _robust_log_stats(area_logs[obj_id])
        if aspect_stats is None or area_stats is None:
            continue
        priors[obj_id] = {
            "log_aspect": aspect_stats,
            "log_area": area_stats,
            "count": len(aspect_logs[obj_id]),
        }
    return priors


def score_extra_detection_row(det_row, obj_id, tracks, priors, image_hw, args):
    x1, y1, x2, y2 = [float(v) for v in det_row[:4]]
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    score = float(det_row[4] * det_row[5])

    if priors and int(obj_id) in priors and not args.disable_extra_priors:
        image_h, image_w = int(image_hw[0]), int(image_hw[1])
        prior = priors[int(obj_id)]
        log_aspect = float(np.log(w / h))
        log_area = float(np.log(max((w * h) / float(max(image_w * image_h, 1)), 1e-8)))
        aspect_penalty = abs(log_aspect - prior["log_aspect"]["median"]) / prior["log_aspect"]["scale"]
        area_penalty = abs(log_area - prior["log_area"]["median"]) / prior["log_area"]["scale"]
        score -= float(args.extra_prior_weight) * (0.5 * aspect_penalty + 0.5 * area_penalty)

    candidate_stub = {"obj_id": int(obj_id), "bbox": np.asarray(det_row[:4], dtype=np.float32)}
    best_track_score = None
    for track in tracks:
        if int(track["obj_id"]) != int(obj_id):
            continue
        match_score = compute_track_match_score(
            track,
            candidate_stub,
            min_iou=float(args.track_min_iou),
            max_center_dist=float(args.track_max_center_dist),
        )
        if match_score is None:
            continue
        if best_track_score is None or match_score > best_track_score:
            best_track_score = match_score
    if best_track_score is not None:
        score += float(args.extra_track_score_weight) * float(best_track_score)

    return score


def filter_ycbv21_for_gdrn(det_out):
    if det_out is None or det_out[0] is None:
        return None
    dets = det_out[0].detach().clone()
    if dets.numel() == 0:
        return None
    keep = dets[:, 6].to(torch.long) < ORANGE_CLS_ID
    ycbv = dets[keep]
    if ycbv.numel() == 0:
        return None
    return [ycbv]


def filter_orange_for_gdrn(det_out):
    if det_out is None or det_out[0] is None:
        return None
    dets = det_out[0].detach().clone()
    if dets.numel() == 0:
        return None
    keep = dets[:, 6].to(torch.long) == ORANGE_CLS_ID
    orange = dets[keep]
    if orange.numel() == 0:
        return None
    scores = orange[:, 4] * orange[:, 5]
    orange = orange[torch.argsort(scores, descending=True)]
    orange[:, 6] = 0
    return [orange]


def filter_single_object_for_gdrn(det_out, obj_id, tracks, priors, image_hw, args):
    if det_out is None or det_out[0] is None:
        return None
    dets = det_out[0].detach().clone()
    if dets.numel() == 0:
        return None
    cls_id = int(obj_id) - 1
    selected = dets[dets[:, 6].to(torch.long) == cls_id]
    if selected.numel() == 0:
        return None

    ranked = []
    for idx in range(selected.shape[0]):
        det_row = selected[idx].detach().cpu().numpy()
        ranked.append((score_extra_detection_row(det_row, obj_id, tracks, priors, image_hw, args), idx))
    ranked.sort(key=lambda item: item[0], reverse=True)
    keep_indices = [idx for _, idx in ranked[: max(int(args.extra_max_input_dets), 1)]]
    selected = selected[keep_indices]
    selected[:, 6] = 0
    return [selected]


def pose_dicts_to_cur_res(pose_dict, det_out, obj_id):
    if not pose_dict or det_out is None or det_out[0] is None:
        return []
    name = "orange"
    if name not in pose_dict:
        return []
    det = det_out[0][0].detach().cpu().numpy()
    pose = pose_dict[name]
    return [
        {
            "obj_id": obj_id,
            "score": float(det[4] * det[5]),
            "bbox_est": det[:4].astype(np.float32),
            "R": pose[:3, :3].astype(np.float32),
            "t": pose[:3, 3].astype(np.float32),
        }
    ]


def keep_bad_orange_pose(cur_res, mesh_vertices_cache, K):
    kept = []
    for res in cur_res:
        vertices = mesh_vertices_cache.get(int(res["obj_id"]))
        if vertices is None:
            continue
        pts_2d = project_pose_points(K=K, R=res["R"], t=res["t"], vertices=vertices)
        if pts_2d.shape[0] < 3:
            continue
        if compute_points_bbox(pts_2d) is None:
            continue
        kept.append(res)
    return kept


def keep_bad_extra_pose(cur_res, mesh_vertices_cache, K):
    kept = []
    for res in cur_res:
        vertices = mesh_vertices_cache.get(int(res["obj_id"]))
        if vertices is None:
            continue
        pts_2d = project_pose_points(K=K, R=res["R"], t=res["t"], vertices=vertices)
        if pts_2d.shape[0] < 3:
            continue
        if compute_points_bbox(pts_2d) is None:
            continue
        kept.append(res)
    return kept


def stabilize_orange_candidate_from_bbox(candidate, K):
    bbox = np.asarray(candidate["bbox"], dtype=np.float32)
    vertices = np.asarray(candidate["vertices"], dtype=np.float32)
    w = max(float(bbox[2] - bbox[0]), 1.0)
    h = max(float(bbox[3] - bbox[1]), 1.0)
    px_diameter = max(w, h)
    mesh_size = np.max(vertices, axis=0) - np.min(vertices, axis=0)
    diameter_m = float(np.max(mesh_size))
    if diameter_m <= 1e-6:
        return candidate

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    f = 0.5 * (fx + fy)
    z = f * diameter_m / px_diameter
    cx = 0.5 * float(bbox[0] + bbox[2])
    cy = 0.5 * float(bbox[1] + bbox[3])
    x = (cx - float(K[0, 2])) * z / fx
    y = (cy - float(K[1, 2])) * z / fy

    stabilized = dict(candidate)
    stabilized["R"] = np.eye(3, dtype=np.float32)
    stabilized["t"] = np.array([x, y, z], dtype=np.float32)
    stabilized["pose"] = np.eye(4, dtype=np.float32)
    stabilized["pose"][:3, :3] = stabilized["R"]
    stabilized["pose"][:3, 3] = stabilized["t"]
    return stabilized


def draw_hull_with_thickness(image, K, track, color, thickness):
    before = image.copy()
    draw_pose_hull(before, K=K, R=track["smooth_R"], t=track["smooth_t"], vertices=track["vertices"], color=color)
    if thickness <= 2:
        image[:] = before
        return image
    pts_2d = project_pose_points(K=K, R=track["smooth_R"], t=track["smooth_t"], vertices=track["vertices"])
    if pts_2d.shape[0] < 3:
        return image
    hull = cv2.convexHull(pts_2d.astype(np.int32))
    cv2.drawContours(image, [hull], -1, color, int(thickness), cv2.LINE_AA)
    return image


def main():
    args = parse_args()
    apply_strict_table_tracking_defaults(args)
    validate_paths(args)

    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise ImportError("pyrealsense2 is not installed in this environment.") from exc

    pipeline, profile = start_realsense_pipeline(rs, args.bag, args.width, args.height, args.fps)
    playback = profile.get_device().as_playback()
    playback.set_real_time(False)

    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    color_intr = color_stream.get_intrinsics()
    color_is_rgb = color_stream.format() == rs.format.rgb8
    stream_w = int(color_intr.width)
    stream_h = int(color_intr.height)
    K = np.array([[color_intr.fx, 0.0, color_intr.ppx], [0.0, color_intr.fy, color_intr.ppy], [0.0, 0.0, 1.0]], dtype=np.float32)
    print(f"Color stream: {stream_w}x{stream_h}, fx={color_intr.fx:.3f}, fy={color_intr.fy:.3f}, cx={color_intr.ppx:.3f}, cy={color_intr.ppy:.3f}")
    table_roi_xyxy = resolve_table_roi(args, stream_w, stream_h)
    if table_roi_xyxy is not None:
        print(f"Using table ROI in {args.table_roi_mode!r} mode: {table_roi_xyxy}")

    streams = profile.get_streams()
    has_depth_stream = any(s.stream_type() == rs.stream.depth for s in streams)
    align = rs.align(rs.stream.color) if has_depth_stream else None
    ensure_bag_has_frames(pipeline, align, require_depth=False, max_attempts=5, timeout_ms=3000)

    yolo_predictor = YoloPredictor(
        exp_name="yolox-x",
        config_file_path=args.yolo_config,
        ckpt_file_path=args.yolo_ckpt,
        fuse=True,
        fp16=False,
    )
    yolo_predictor.cfg.conf_thr = float(args.det_score_thr)
    yolo_predictor.cfg.nms_thr = float(args.det_nms_thr)

    ycbv_predictor = None
    orange_predictor = None
    if not args.new_objects_only:
        ycbv_predictor = GdrnPredictor(
            config_file_path=args.ycbv_gdrn_config,
            ckpt_file_path=args.ycbv_gdrn_ckpt,
            path_to_obj_models=args.ycbv_models_dir,
            objs=YCBV21_OBJS,
            vertex_scale=0.001,
            camera_K=K,
            depth_scale=1.0,
            use_depth_refine=False,
            use_pnp=bool(args.ycbv_use_pnp),
        )
        orange_predictor = GdrnPredictor(
            config_file_path=args.orange_gdrn_config,
            ckpt_file_path=args.orange_gdrn_ckpt,
            path_to_obj_models=args.orange_models_dir,
            objs={ORANGE_OBJ_ID: "orange"},
            vertex_scale=1.0,
            camera_K=K,
            depth_scale=1.0,
            use_depth_refine=False,
            use_pnp=bool(args.orange_use_pnp),
        )

    selected_extra_ids = [int(value) for value in args.extra_obj_ids.split(",") if value.strip()]
    extra_predictors = {}
    for obj_id in selected_extra_ids:
        obj_name = CUSTOM_OBJS[obj_id]
        config_root, output_root, models_dir, train_root = get_custom_paths(args, obj_id)
        extra_predictors[obj_id] = GdrnPredictor(
            config_file_path=osp.join(config_root, CUSTOM_CONFIG_NAMES[obj_id]),
            ckpt_file_path=osp.join(output_root, CUSTOM_OUTPUT_NAMES[obj_id], "model_final.pth"),
            path_to_obj_models=models_dir,
            objs={obj_id: obj_name},
            vertex_scale=1.0,
            camera_K=K,
            depth_scale=1.0,
            use_depth_refine=False,
            use_pnp=bool(args.extra_use_pnp),
        )

    extra_det_priors = {}
    if not args.disable_extra_priors:
        grouped_ids = {}
        for obj_id in selected_extra_ids:
            config_root, output_root, models_dir, train_root = get_custom_paths(args, obj_id)
            grouped_ids.setdefault(train_root, []).append(obj_id)
        for train_root, obj_ids in grouped_ids.items():
            extra_det_priors.update(
                load_extra_detection_priors(
                    train_root,
                    obj_ids,
                    image_hw=(stream_h, stream_w),
                )
            )
        if extra_det_priors:
            print("Loaded custom detection priors:")
            for obj_id in selected_extra_ids:
                prior = extra_det_priors.get(obj_id)
                if prior is None:
                    continue
                print(f"  obj_id={obj_id} count={prior['count']}")

    mesh_vertices_cache = {}
    if not args.new_objects_only:
        mesh_vertices_cache.update(build_mesh_vertex_cache(args.ycbv_models_dir, YCBV21_OBJS.keys()))
        mesh_vertices_cache.update(build_mesh_vertex_cache(args.orange_models_dir, [ORANGE_OBJ_ID]))
    extra_ids = [obj_id for obj_id in selected_extra_ids if obj_id not in FRUIT_OBJ_IDS]
    fruit_ids = [obj_id for obj_id in selected_extra_ids if obj_id in FRUIT_OBJ_IDS]
    if extra_ids:
        mesh_vertices_cache.update(build_mesh_vertex_cache(args.extra_models_dir, extra_ids))
    if fruit_ids:
        mesh_vertices_cache.update(build_mesh_vertex_cache(args.fruit_models_dir, fruit_ids))

    os.makedirs(osp.dirname(args.save_video), exist_ok=True)
    writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (stream_w, stream_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for: {args.save_video}")
    if args.save_frames_dir:
        os.makedirs(args.save_frames_dir, exist_ok=True)

    tracks = []
    next_track_id = 0
    frame_idx = 0
    processed_frames = 0
    inference_steps = 0
    infer_times = []
    filter_totals = empty_filter_stats()
    metrics = empty_tracking_metrics()

    try:
        while True:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=3000)
            except RuntimeError as exc:
                if "Frame didn't arrive within" in str(exc):
                    break
                raise
            if align is not None:
                frames = align.process(frames)
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            frame_idx += 1
            processed_frames += 1
            color = np.asanyarray(color_frame.get_data())
            if color_is_rgb:
                color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
            vis = color.copy()

            if frame_idx % int(args.frame_step) == 0:
                inference_steps += 1
                t0 = time.time()
                if table_roi_xyxy is not None and args.table_roi_mode == "crop":
                    yolo_input = crop_image_for_table_roi(color, table_roi_xyxy)
                else:
                    yolo_input = color
                det_raw = run_yolo_inference(
                    yolo_predictor,
                    yolo_input,
                    class_agnostic_nms=bool(args.det_class_agnostic_nms),
                    keep_single_instance=bool(args.det_keep_single_instance),
                )
                det_out = filter_yolo_outputs(
                    yolo_predictor,
                    yolo_input,
                    det_raw,
                    score_thr=float(args.det_score_thr),
                    min_box_size=float(args.min_box_size),
                    max_dets_per_class=int(args.max_dets_per_class),
                )
                if table_roi_xyxy is not None:
                    if args.table_roi_mode == "crop":
                        det_out = remap_detections_from_roi(det_out, table_roi_xyxy)
                    else:
                        det_out = filter_detections_by_roi(det_out, table_roi_xyxy)
                candidates = []

                ycbv_det = None if ycbv_predictor is None else filter_ycbv21_for_gdrn(det_out)
                if ycbv_det is not None:
                    data = ycbv_predictor.preprocessing(ycbv_det, color)
                    if data is not None:
                        out = ycbv_predictor.inference(data)
                        ycbv_predictor.postprocessing(data, out)
                        filtered, stats = filter_pose_results(
                            data.get("cur_res", []),
                            mesh_vertices_cache,
                            K,
                            max_growth=float(args.max_pose_box_growth),
                            max_center_offset=float(args.max_pose_center_offset),
                            min_iou=float(args.min_pose_bbox_iou),
                        )
                        add_stats(filter_totals, stats)
                        for res in filtered:
                            cand = detection_to_candidate(res, ycbv_predictor, mesh_vertices_cache, K)
                            if cand is not None:
                                candidates.append(cand)

                orange_det = None if orange_predictor is None else filter_orange_for_gdrn(det_out)
                if orange_det is not None:
                    data = orange_predictor.preprocessing(orange_det, color)
                    if data is not None:
                        out = orange_predictor.inference(data)
                        orange_predictor.postprocessing(data, out)
                        orange_res = data.get("cur_res", [])
                        if args.keep_bad_orange_pose:
                            filtered = keep_bad_orange_pose(orange_res, mesh_vertices_cache, K)
                            stats = empty_filter_stats()
                            stats["num_pose_candidates"] = len(orange_res)
                            stats["num_pose_kept"] = len(filtered)
                        else:
                            filtered, stats = filter_pose_results(
                                orange_res,
                                mesh_vertices_cache,
                                K,
                                max_growth=float(args.max_pose_box_growth),
                                max_center_offset=float(args.max_pose_center_offset),
                                min_iou=float(args.min_pose_bbox_iou),
                            )
                        add_stats(filter_totals, stats)
                        for res in filtered:
                            cand = detection_to_candidate(res, orange_predictor, mesh_vertices_cache, K)
                            if cand is not None:
                                if args.orange_pose_from_bbox:
                                    cand = stabilize_orange_candidate_from_bbox(cand, K)
                                candidates.append(cand)

                for obj_id, predictor in extra_predictors.items():
                    single_det = filter_single_object_for_gdrn(
                        det_out,
                        obj_id,
                        tracks=tracks,
                        priors=extra_det_priors,
                        image_hw=(stream_h, stream_w),
                        args=args,
                    )
                    if single_det is None:
                        continue
                    data = predictor.preprocessing(single_det, color)
                    if data is None:
                        continue
                    out = predictor.inference(data)
                    predictor.postprocessing(data, out)
                    extra_res = data.get("cur_res", [])
                    if args.keep_bad_extra_pose:
                        filtered = keep_bad_extra_pose(extra_res, mesh_vertices_cache, K)
                        stats = empty_filter_stats()
                        stats["num_pose_candidates"] = len(extra_res)
                        stats["num_pose_kept"] = len(filtered)
                    else:
                        filtered, stats = filter_pose_results(
                            extra_res,
                            mesh_vertices_cache,
                            K,
                            max_growth=float(
                                args.extra_max_pose_box_growth
                                if args.extra_max_pose_box_growth is not None
                                else args.max_pose_box_growth
                            ),
                            max_center_offset=float(
                                args.extra_max_pose_center_offset
                                if args.extra_max_pose_center_offset is not None
                                else args.max_pose_center_offset
                            ),
                            min_iou=float(
                                args.extra_min_pose_bbox_iou
                                if args.extra_min_pose_bbox_iou is not None
                                else args.min_pose_bbox_iou
                            ),
                        )
                    add_stats(filter_totals, stats)
                    for res in filtered:
                        cand = detection_to_candidate(res, predictor, mesh_vertices_cache, K)
                        if cand is not None:
                            candidates.append(cand)

                tracks, next_track_id = update_tracks(
                    tracks=tracks,
                    candidates=candidates,
                    next_track_id=next_track_id,
                    args=args,
                    metrics=metrics,
                )
                infer_times.append(time.time() - t0)
                if len(infer_times) > 100:
                    infer_times.pop(0)
            else:
                for track in tracks:
                    track["missed"] += 1
                    track["age"] += 1
                tracks = [track for track in tracks if track["missed"] <= int(args.track_max_missed)]

            display_tracks = get_display_tracks(tracks, int(args.track_hold_frames), int(args.track_min_hits))
            for track in display_tracks:
                color_hull = (255, 0, 0)
                obj_id = int(track["obj_id"])
                if obj_id == ORANGE_OBJ_ID:
                    color_hull = (0, 140, 255)
                elif obj_id == 23:
                    color_hull = (255, 255, 0)
                elif obj_id == 24:
                    color_hull = (255, 0, 255)
                elif obj_id == 25:
                    color_hull = (0, 255, 255)
                elif obj_id == 26:
                    color_hull = (0, 200, 120)
                elif obj_id == 27:
                    color_hull = (0, 0, 255)
                elif obj_id == 28:
                    color_hull = (0, 255, 255)
                elif obj_id == 29:
                    color_hull = (180, 0, 255)
                elif obj_id == 30:
                    color_hull = (0, 255, 0)
                draw_hull_with_thickness(vis, K, track, color_hull, int(args.hull_thickness))

            writer.write(vis)
            if args.save_frames_dir:
                cv2.imwrite(osp.join(args.save_frames_dir, f"frame_{frame_idx:06d}.jpg"), vis)
            if not args.no_display:
                cv2.imshow("smoothed_pose_hulls", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        writer.release()
        pipeline.stop()
        if not args.no_display:
            cv2.destroyAllWindows()

    print(f"Saved video: {args.save_video}")
    print(f"Processed frames: {processed_frames}")
    print(f"Inference steps: {inference_steps}")
    if infer_times:
        print(f"Average inference time: {1000.0 * float(np.mean(infer_times)):.1f} ms")
    print("Pose filter summary:")
    for key in sorted(filter_totals):
        print(f"  {key}: {filter_totals[key]}")
    print("Tracking summary:")
    for key in ("created_tracks", "dropped_tracks", "matched_updates", "mug_symmetry_corrections"):
        print(f"  {key}: {metrics[key]}")


if __name__ == "__main__":
    main()
