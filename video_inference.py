"""Run YOLO + GDRN inference on Intel RealSense .bag streams.

This script reads color/depth from a recorded `.bag` file and runs the
existing two-stage pipeline in a frame loop:
1) detect objects with YOLOX
2) estimate 6D poses with GDRN

Example:
    python core/gdrn_modeling/demo/realsense_bag_live_demo.py \
      --yolo-config /path/to/yolox_config.py \
      --yolo-ckpt /path/to/yolox_model.pth \
      --gdrn-config /path/to/gdrn_config.py \
      --gdrn-ckpt /path/to/gdrn_model.pth

YCBV-style classes:
    python core/gdrn_modeling/demo/realsense_bag_live_demo.py \
      --bag /path/to/recording.bag \
      --obj-ids 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21
"""

import argparse
import glob
import os
import os.path as osp
import sys
import tempfile
import time
from contextlib import ExitStack

import cv2
import numpy as np
import torch
import trimesh
from torch import nn
from detectron2.evaluation import inference_context

cur_dir = osp.dirname(osp.abspath(__file__))
repo_if_copied = cur_dir
repo_if_in_demo = osp.normpath(osp.join(cur_dir, "../../.."))
if osp.exists(osp.join(repo_if_copied, "core/gdrn_modeling/demo/predictor_yolo.py")):
    PROJ_ROOT = repo_if_copied
else:
    PROJ_ROOT = repo_if_in_demo
sys.path.insert(0, PROJ_ROOT)

try:
    from core.gdrn_modeling.demo.predictor_yolo import YoloPredictor
    from core.gdrn_modeling.demo.predictor_gdrn import GdrnPredictor
except ImportError:
    from predictor_yolo import YoloPredictor
    from predictor_gdrn import GdrnPredictor


def parse_obj_ids(raw_ids):
    if raw_ids is None or raw_ids.strip() == "":
        return None
    ids = [int(x.strip()) for x in raw_ids.split(",") if x.strip()]
    return sorted(ids)


def parse_args():
    parser = argparse.ArgumentParser("RealSense .bag live inference demo")
    parser.add_argument(
        "--bag",
        default=None,
        help="Path to RealSense .bag file. If omitted, use the most recently modified .bag in my_test_scene/rosbags",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frame-step", type=int, default=1, help="Run inference every N frames")
    parser.add_argument("--det-score-thr", type=float, default=0.6, help="YOLO detection score threshold.")
    parser.add_argument("--det-nms-thr", type=float, default=0.45, help="YOLO NMS threshold.")
    parser.add_argument(
        "--det-class-agnostic-nms",
        action="store_true",
        help="Use one NMS pool across all classes. Default keeps NMS class-aware.",
    )
    parser.add_argument(
        "--det-keep-single-instance",
        action="store_true",
        help="Keep only the best detection per class. Leave disabled when multiple equal objects can appear.",
    )
    parser.add_argument(
        "--max-dets-per-class",
        type=int,
        default=0,
        help="Optional cap after filtering. 0 keeps all detections per class.",
    )
    parser.add_argument("--min-box-size", type=float, default=20.0, help="Minimum bbox width/height in pixels.")
    parser.add_argument(
        "--max-pose-box-growth",
        type=float,
        default=0.30,
        help="Maximum allowed projected pose bbox growth over the 2D detection bbox per dimension.",
    )
    parser.add_argument(
        "--max-pose-center-offset",
        type=float,
        default=0.25,
        help="Maximum allowed projected pose bbox center offset, normalized by the detection bbox diagonal.",
    )
    parser.add_argument(
        "--min-pose-bbox-iou",
        type=float,
        default=0.10,
        help="Minimum IoU between the detection bbox and the projected pose bbox.",
    )
    parser.add_argument(
        "--track-min-iou",
        type=float,
        default=0.10,
        help="Minimum bbox IoU used for greedy track-to-detection association.",
    )
    parser.add_argument(
        "--track-max-center-dist",
        type=float,
        default=0.35,
        help="Maximum normalized bbox-center distance used for greedy association.",
    )
    parser.add_argument(
        "--track-max-missed",
        type=int,
        default=3,
        help="Maximum number of consecutive missed inference steps before a track is dropped.",
    )
    parser.add_argument(
        "--track-min-hits",
        type=int,
        default=2,
        help="Minimum matched updates before a track is displayed as stable.",
    )
    parser.add_argument(
        "--track-hold-frames",
        type=int,
        default=2,
        help="Number of missed inference steps for which the last smoothed pose can still be displayed.",
    )
    parser.add_argument(
        "--translation-ema-alpha",
        type=float,
        default=0.35,
        help="EMA alpha used to smooth pose translation.",
    )
    parser.add_argument(
        "--rotation-slerp-alpha",
        type=float,
        default=0.35,
        help="SLERP interpolation factor used to smooth pose rotation.",
    )
    parser.add_argument(
        "--static-translation-thr",
        type=float,
        default=0.005,
        help="Static-motion split threshold for translation jump in meters.",
    )
    parser.add_argument(
        "--static-rotation-thr-deg",
        type=float,
        default=3.0,
        help="Static-motion split threshold for rotation jump in degrees.",
    )
    parser.add_argument(
        "--mug-obj-id",
        type=int,
        default=14,
        help="Object id of the mug for symmetry-aware pose stabilization.",
    )
    parser.add_argument(
        "--mug-symmetry-axis",
        type=str,
        default="y",
        choices=("x", "y", "z"),
        help="Object-frame symmetry axis used for the mug continuity correction.",
    )
    parser.add_argument(
        "--mug-symmetry-samples",
        type=int,
        default=72,
        help="Number of discrete rotations sampled around the mug symmetry axis.",
    )
    parser.add_argument(
        "--mug-rotation-jump-thr-deg",
        type=float,
        default=35.0,
        help="Only apply mug symmetry correction when the rotation jump exceeds this threshold.",
    )
    parser.add_argument(
        "--mug-translation-jump-thr",
        type=float,
        default=0.03,
        help="Maximum translation jump in meters for mug symmetry correction to be considered.",
    )
    parser.add_argument(
        "--mug-translation-ema-alpha",
        type=float,
        default=0.20,
        help="EMA alpha used for mug translation smoothing.",
    )
    parser.add_argument(
        "--mug-rotation-slerp-alpha",
        type=float,
        default=0.18,
        help="SLERP alpha used for mug rotation smoothing.",
    )
    parser.add_argument(
        "--mug-static-translation-thr",
        type=float,
        default=0.006,
        help="Translation threshold in meters below which the mug is treated as static.",
    )
    parser.add_argument(
        "--mug-static-rotation-thr-deg",
        type=float,
        default=8.0,
        help="Rotation threshold in degrees below which the mug is treated as static.",
    )
    parser.add_argument(
        "--mug-static-min-updates",
        type=int,
        default=5,
        help="Number of consecutive near-static updates before mug rotation freeze is enabled.",
    )
    parser.add_argument(
        "--mug-static-freeze-max-jump-deg",
        type=float,
        default=12.0,
        help="While the mug is static, rotation updates larger than this are frozen unless confirmed.",
    )
    parser.add_argument(
        "--mug-rotation-confirmation-frames",
        type=int,
        default=3,
        help="Number of consecutive similar mug rotations required before unlocking a frozen static mug orientation.",
    )
    parser.add_argument(
        "--mug-confirmation-angle-thr-deg",
        type=float,
        default=10.0,
        help="Angular consistency threshold in degrees for confirming a new static mug orientation.",
    )
    parser.add_argument(
        "--obj-ids",
        type=str,
        default="1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21",
        help="Comma-separated obj ids. Default is YCBV ids 1..21.",
    )

    parser.add_argument("--yolo-config", default=None, help="Path to your YOLO config file.")
    parser.add_argument("--yolo-ckpt", default=None, help="Path to your YOLO checkpoint file.")
    parser.add_argument("--gdrn-config", default=None, help="Path to your GDRN config file.")
    parser.add_argument("--gdrn-ckpt", default=None, help="Path to your GDRN checkpoint file.")
    parser.add_argument("--camera-json", default=None, help="Optional camera json path. If omitted, use .bag intrinsics.")
    parser.add_argument(
        "--models-dir",
        default=osp.join(PROJ_ROOT, "datasets/BOP_DATASETS/ycbv/models"),
    )
    parser.add_argument(
        "--save-video",
        default=None,
        help="Optional output .mp4 path to save live visualization.",
    )
    parser.add_argument(
        "--save-frames-dir",
        default=None,
        help="Optional directory to save per-frame visualization images.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable cv2.imshow (useful on headless machines).",
    )
    parser.add_argument(
        "--require-depth",
        action="store_true",
        help="Require depth stream in the bag. By default, color-only bags are allowed.",
    )
    return parser.parse_args()


def resolve_bag_path(raw_bag):
    if raw_bag is not None:
        return raw_bag
    bag_dir = osp.join(PROJ_ROOT, "my_test_scene/rosbags")
    bag_paths = glob.glob(osp.join(bag_dir, "*.bag"))
    if len(bag_paths) > 0:
        # Pick the most recently modified bag when --bag is omitted.
        return max(bag_paths, key=osp.getmtime)
    raise FileNotFoundError(
        "No .bag file provided and no default bag found in my_test_scene/rosbags."
    )


def _looks_like_placeholder(path_value):
    return path_value is None or path_value.strip() in {"...", "…", ""}


def _pick_existing_path(preferred_paths):
    for p in preferred_paths:
        if p and osp.exists(p):
            return p
    return None


def resolve_model_paths(args):
    """Resolve CLI paths; if omitted/placeholder, fall back to common YCBV defaults."""
    candidates = {
        "yolo_config": [
            osp.join(
                PROJ_ROOT,
                "configs/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_pbr_ycbv_bop_test.py",
            ),
        ],
        "yolo_ckpt": [
            osp.join(
                PROJ_ROOT,
                "output/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_pbr_ycbv_bop_test/model_final.pth",
            ),
        ],
        "gdrn_config": [
            osp.join(
                PROJ_ROOT,
                "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py",
            ),
        ],
        "gdrn_ckpt": [
            osp.join(
                PROJ_ROOT,
                "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth",
            ),
            osp.join(
                PROJ_ROOT,
                "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final.pth",
            ),
        ],
    }

    resolved = {}
    for name in ("yolo_config", "yolo_ckpt", "gdrn_config", "gdrn_ckpt"):
        raw = getattr(args, name)
        if _looks_like_placeholder(raw):
            picked = _pick_existing_path(candidates[name])
            if picked is None:
                tried = "\n  - ".join(candidates[name])
                raise FileNotFoundError(
                    f"--{name.replace('_', '-')} missing and no default found.\nTried:\n  - {tried}"
                )
            resolved[name] = picked
            print(f"ℹ️ Using default {name.replace('_', '-')}: {picked}")
        else:
            resolved[name] = raw

    return resolved


def validate_runtime_paths(args, resolved_paths):
    """Validate resolved file arguments early with actionable messages."""
    for name, path_value in resolved_paths.items():
        if not osp.exists(path_value):
            raise FileNotFoundError(f"--{name.replace('_', '-')} not found: {path_value}")

    valid_cfg_ext = (".py", ".yml", ".yaml")
    for cfg_name in ("yolo_config", "gdrn_config"):
        cfg_path = resolved_paths[cfg_name]
        if not cfg_path.lower().endswith(valid_cfg_ext):
            raise ValueError(
                f"--{cfg_name.replace('_', '-')} must be a python/yaml config file, got: {cfg_path}"
            )

    if not osp.isdir(args.models_dir):
        raise FileNotFoundError(f"--models-dir not found: {args.models_dir}")


def draw_detections(image, detections):
    if detections is None or detections[0] is None:
        return image
    dets = detections[0].detach().cpu().numpy()
    for det in dets:
        x1, y1, x2, y2 = det[:4].astype(np.int32)
        score = float(det[4] * det[5])
        cls_id = int(det[6])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            f"cls={cls_id} s={score:.2f}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return image


def run_yolo_inference(
    yolo_predictor,
    image,
    class_agnostic_nms=False,
    keep_single_instance=False,
):
    """Run YOLO while allowing multiple instances of the same class."""
    img, _ = yolo_predictor.preproc(image, None, yolo_predictor.cfg.test_size)
    img = torch.from_numpy(img).unsqueeze(0).cuda()
    if yolo_predictor.args.fp16:
        img = img.float()
        img = img.type(torch.cuda.HalfTensor)

    with ExitStack() as stack:
        if isinstance(yolo_predictor.model, nn.Module):
            stack.enter_context(inference_context(yolo_predictor.model))
        stack.enter_context(torch.no_grad())
        if yolo_predictor.args.fp16:
            yolo_predictor.model = yolo_predictor.model.half()
        outputs = yolo_predictor.model(img, cfg=yolo_predictor.cfg)
        return yolo_predictor.postprocess(
            outputs["det_preds"],
            yolo_predictor.cfg.num_classes,
            yolo_predictor.cfg.conf_thr,
            yolo_predictor.cfg.nms_thr,
            class_agnostic=class_agnostic_nms,
            keep_single_instance=keep_single_instance,
        )


def filter_yolo_outputs(
    yolo_predictor,
    image,
    detections,
    score_thr=0.6,
    min_box_size=20.0,
    max_dets_per_class=0,
    force_rescale=None,
):
    """Filter/rescale YOLO detections to match the original image coordinates."""
    if detections is None or len(detections) == 0 or detections[0] is None or detections[0].numel() == 0:
        return detections

    dets = detections[0]
    img_h, img_w = image.shape[:2]
    test_h, test_w = yolo_predictor.cfg.test_size
    resize_ratio = min(float(test_h) / float(img_h), float(test_w) / float(img_w))

    # Some paths return detections in resized-test coordinates.
    det_xyxy = dets[:, 0:4].detach().cpu()
    max_x = float(torch.max(det_xyxy[:, [0, 2]]))
    max_y = float(torch.max(det_xyxy[:, [1, 3]]))
    if force_rescale is None:
        needs_rescale = (
            resize_ratio != 1.0
            and max_x <= (test_w + 5)
            and max_y <= (test_h + 5)
        )
    else:
        needs_rescale = bool(force_rescale) and resize_ratio != 1.0

    kept = []
    for det in dets:
        x1, y1, x2, y2 = det[0:4].detach().cpu().numpy().astype(np.float32)
        if needs_rescale:
            x1 /= resize_ratio
            y1 /= resize_ratio
            x2 /= resize_ratio
            y2 /= resize_ratio

        score = float(det[4].item() * det[5].item())
        if score < score_thr:
            continue

        x1 = max(0.0, min(float(x1), float(img_w - 1)))
        y1 = max(0.0, min(float(y1), float(img_h - 1)))
        x2 = max(0.0, min(float(x2), float(img_w - 1)))
        y2 = max(0.0, min(float(y2), float(img_h - 1)))
        if (x2 - x1) < min_box_size or (y2 - y1) < min_box_size:
            continue

        kept.append([x1, y1, x2, y2, float(det[4].item()), float(det[5].item()), float(det[6].item())])

    if len(kept) == 0:
        return [None]

    if max_dets_per_class and max_dets_per_class > 0:
        kept_by_class = {}
        for det in kept:
            cls_id = int(det[6])
            kept_by_class.setdefault(cls_id, []).append(det)
        kept = []
        for cls_id in sorted(kept_by_class):
            cls_dets = sorted(kept_by_class[cls_id], key=lambda det: det[4] * det[5], reverse=True)
            kept.extend(cls_dets[:max_dets_per_class])

    kept_tensor = torch.tensor(kept, dtype=dets.dtype, device=dets.device)
    return [kept_tensor]


def build_mesh_vertex_cache(models_dir, obj_ids):
    cache = {}
    for obj_id in obj_ids:
        mesh_path = osp.join(models_dir, f"obj_{obj_id:06d}.ply")
        if not osp.exists(mesh_path):
            continue
        mesh = trimesh.load(mesh_path)
        if isinstance(mesh, trimesh.Scene):
            if len(mesh.geometry) == 0:
                continue
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
        vertices = np.array(mesh.vertices, dtype=np.float32)
        if vertices.size == 0:
            continue
        # Convert mm->m when mesh uses millimeter units.
        if float(np.max(np.abs(vertices))) > 10.0:
            vertices = vertices / 1000.0
        cache[obj_id] = vertices
    return cache


def draw_pose_hull(image, K, R, t, vertices, color=(255, 0, 0)):
    pts_2d = project_pose_points(K=K, R=R, t=t, vertices=vertices)
    if pts_2d.shape[0] < 3:
        return image
    hull = cv2.convexHull(pts_2d.astype(np.int32))
    cv2.drawContours(image, [hull], -1, color, 2, cv2.LINE_AA)
    return image


def project_pose_points(K, R, t, vertices):
    pts_cam = (vertices @ R.T) + t.reshape(1, 3)
    valid = pts_cam[:, 2] > 1e-6
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float32)

    pts_cam = pts_cam[valid]
    pts_2d_h = pts_cam @ K.T
    return (pts_2d_h[:, :2] / pts_2d_h[:, 2:3]).astype(np.float32)


def compute_points_bbox(points_2d):
    if points_2d.shape[0] == 0:
        return None
    min_xy = np.min(points_2d, axis=0)
    max_xy = np.max(points_2d, axis=0)
    return np.array([min_xy[0], min_xy[1], max_xy[0], max_xy[1]], dtype=np.float32)


def compute_bbox_center(bbox):
    return np.array([0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])], dtype=np.float32)


def compute_bbox_iou(box_a, box_b):
    inter_x1 = max(float(box_a[0]), float(box_b[0]))
    inter_y1 = max(float(box_a[1]), float(box_b[1]))
    inter_x2 = min(float(box_a[2]), float(box_b[2]))
    inter_y2 = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union_area = area_a + area_b - inter_area
    if union_area <= 1e-6:
        return 0.0
    return inter_area / union_area


def pose_bbox_within_detection_growth(det_bbox, pose_bbox, max_growth=0.30):
    det_w = max(float(det_bbox[2] - det_bbox[0]), 1.0)
    det_h = max(float(det_bbox[3] - det_bbox[1]), 1.0)
    pose_w = max(float(pose_bbox[2] - pose_bbox[0]), 1.0)
    pose_h = max(float(pose_bbox[3] - pose_bbox[1]), 1.0)
    max_w = det_w * (1.0 + max_growth)
    max_h = det_h * (1.0 + max_growth)
    return pose_w <= max_w and pose_h <= max_h


def pose_center_within_detection_offset(det_bbox, pose_bbox, max_offset):
    det_center = compute_bbox_center(det_bbox)
    pose_center = compute_bbox_center(pose_bbox)
    det_w = max(float(det_bbox[2] - det_bbox[0]), 1.0)
    det_h = max(float(det_bbox[3] - det_bbox[1]), 1.0)
    det_diag = max(float(np.hypot(det_w, det_h)), 1.0)
    center_offset = float(np.linalg.norm(pose_center - det_center))
    return center_offset <= (max_offset * det_diag)


def filter_pose_results(cur_res_list, mesh_vertices_cache, K, max_growth, max_center_offset, min_iou):
    filtered_res = []
    stats = {
        "num_pose_candidates": 0,
        "num_pose_kept": 0,
        "rejected_missing_mesh": 0,
        "rejected_invalid_projection": 0,
        "rejected_growth": 0,
        "rejected_center": 0,
        "rejected_iou": 0,
    }

    for res in cur_res_list:
        stats["num_pose_candidates"] += 1
        vertices = mesh_vertices_cache.get(int(res["obj_id"]))
        if vertices is None:
            stats["rejected_missing_mesh"] += 1
            continue

        pts_2d = project_pose_points(K=K, R=res["R"], t=res["t"], vertices=vertices)
        if pts_2d.shape[0] < 3:
            stats["rejected_invalid_projection"] += 1
            continue

        pose_bbox = compute_points_bbox(pts_2d)
        det_bbox = np.asarray(res["bbox_est"], dtype=np.float32)
        if not pose_bbox_within_detection_growth(det_bbox=det_bbox, pose_bbox=pose_bbox, max_growth=max_growth):
            stats["rejected_growth"] += 1
            continue

        if not pose_center_within_detection_offset(det_bbox=det_bbox, pose_bbox=pose_bbox, max_offset=max_center_offset):
            stats["rejected_center"] += 1
            continue

        bbox_iou = compute_bbox_iou(det_bbox, pose_bbox)
        if bbox_iou < min_iou:
            stats["rejected_iou"] += 1
            continue

        filtered_res.append(res)
        stats["num_pose_kept"] += 1

    return filtered_res, stats


def rotation_matrix_to_quaternion(R):
    R = np.asarray(R, dtype=np.float64)
    q = np.empty(4, dtype=np.float64)
    trace = np.trace(R)
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        q[0] = 0.25 / s
        q[1] = (R[2, 1] - R[1, 2]) * s
        q[2] = (R[0, 2] - R[2, 0]) * s
        q[3] = (R[1, 0] - R[0, 1]) * s
    else:
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-12))
            q[0] = (R[2, 1] - R[1, 2]) / s
            q[1] = 0.25 * s
            q[2] = (R[0, 1] + R[1, 0]) / s
            q[3] = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 1e-12))
            q[0] = (R[0, 2] - R[2, 0]) / s
            q[1] = (R[0, 1] + R[1, 0]) / s
            q[2] = 0.25 * s
            q[3] = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 1e-12))
            q[0] = (R[1, 0] - R[0, 1]) / s
            q[1] = (R[0, 2] + R[2, 0]) / s
            q[2] = (R[1, 2] + R[2, 1]) / s
            q[3] = 0.25 * s
    q /= max(np.linalg.norm(q), 1e-12)
    return q.astype(np.float32)


def quaternion_to_rotation_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    q /= max(np.linalg.norm(q), 1e-12)
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def quaternion_conjugate(q):
    q = np.asarray(q, dtype=np.float32).copy()
    q[1:] *= -1.0
    return q


def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = np.asarray(q1, dtype=np.float64)
    w2, x2, y2, z2 = np.asarray(q2, dtype=np.float64)
    q = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )
    q /= max(np.linalg.norm(q), 1e-12)
    return q


def quaternion_angle_deg(q):
    q = np.asarray(q, dtype=np.float64)
    q /= max(np.linalg.norm(q), 1e-12)
    w = float(np.clip(abs(q[0]), -1.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(w)))


def slerp_quaternion(q0, q1, alpha):
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    q0 /= max(np.linalg.norm(q0), 1e-12)
    q1 /= max(np.linalg.norm(q1), 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = np.clip(dot, -1.0, 1.0)
    if dot > 0.9995:
        q = q0 + alpha * (q1 - q0)
        q /= max(np.linalg.norm(q), 1e-12)
        return q.astype(np.float32)
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta = theta_0 * alpha
    sin_theta = np.sin(theta)
    s0 = np.sin(theta_0 - theta) / max(sin_theta_0, 1e-12)
    s1 = sin_theta / max(sin_theta_0, 1e-12)
    q = s0 * q0 + s1 * q1
    q /= max(np.linalg.norm(q), 1e-12)
    return q.astype(np.float32)


def rotation_angle_deg(R_prev, R_cur):
    r_rel = np.asarray(R_prev, dtype=np.float64).T @ np.asarray(R_cur, dtype=np.float64)
    cos_theta = (np.trace(r_rel) - 1.0) * 0.5
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def axis_name_to_vector(axis_name):
    if axis_name == "x":
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if axis_name == "y":
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return np.array([0.0, 0.0, 1.0], dtype=np.float32)


def axis_angle_to_rotation_matrix(axis, angle_rad):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= max(np.linalg.norm(axis), 1e-12)
    x, y, z = axis
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float32,
    )


def decompose_swing_twist(q, axis):
    q = np.asarray(q, dtype=np.float64)
    q /= max(np.linalg.norm(q), 1e-12)
    axis = np.asarray(axis, dtype=np.float64)
    axis /= max(np.linalg.norm(axis), 1e-12)
    proj = axis * np.dot(q[1:], axis)
    twist = np.array([q[0], proj[0], proj[1], proj[2]], dtype=np.float64)
    if np.linalg.norm(twist) < 1e-12:
        twist = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        twist /= np.linalg.norm(twist)
    swing = quaternion_multiply(q.astype(np.float32), quaternion_conjugate(twist.astype(np.float32)))
    return swing.astype(np.float32), twist.astype(np.float32)


def maybe_stabilize_mug_candidate(track, candidate, args):
    if int(candidate["obj_id"]) != int(args.mug_obj_id):
        return candidate, False

    raw_translation_jump = float(np.linalg.norm(candidate["t"] - track["raw_t"]))
    raw_rotation_jump = rotation_angle_deg(track["smooth_R"], candidate["R"])
    if raw_translation_jump > float(args.mug_translation_jump_thr):
        return candidate, False
    if raw_rotation_jump < float(args.mug_rotation_jump_thr_deg):
        return candidate, False

    axis = axis_name_to_vector(args.mug_symmetry_axis)
    best_R = candidate["R"]
    best_angle = raw_rotation_jump
    num_samples = max(int(args.mug_symmetry_samples), 8)
    for angle in np.linspace(0.0, 2.0 * np.pi, num_samples, endpoint=False):
        sym_R = candidate["R"] @ axis_angle_to_rotation_matrix(axis, angle)
        angle_to_prev = rotation_angle_deg(track["smooth_R"], sym_R)
        if angle_to_prev < best_angle:
            best_angle = angle_to_prev
            best_R = sym_R.astype(np.float32)

    if best_angle + 1e-6 >= raw_rotation_jump:
        return candidate, False

    stabilized = dict(candidate)
    stabilized["R"] = best_R
    stabilized["pose"] = build_pose_matrix(best_R, stabilized["t"])
    return stabilized, True


def build_pose_matrix(R, t):
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = np.asarray(R, dtype=np.float32)
    pose[:3, 3] = np.asarray(t, dtype=np.float32).reshape(3)
    return pose


def detection_to_candidate(res, predictor, mesh_vertices_cache, K):
    obj_id = int(res["obj_id"])
    obj_name = predictor.objs.get(obj_id)
    vertices = mesh_vertices_cache.get(obj_id)
    if obj_name is None or vertices is None:
        return None
    bbox = np.asarray(res["bbox_est"], dtype=np.float32)
    R = np.asarray(res["R"], dtype=np.float32)
    t = np.asarray(res["t"], dtype=np.float32).reshape(3)
    return {
        "obj_id": obj_id,
        "obj_name": obj_name,
        "bbox": bbox,
        "R": R,
        "t": t,
        "pose": build_pose_matrix(R, t),
        "vertices": vertices,
        "score": float(res.get("score", 1.0)),
    }


def compute_track_match_score(track, candidate, min_iou, max_center_dist):
    if int(track["obj_id"]) != int(candidate["obj_id"]):
        return None
    bbox_iou = compute_bbox_iou(track["bbox"], candidate["bbox"])
    track_center = compute_bbox_center(track["bbox"])
    cand_center = compute_bbox_center(candidate["bbox"])
    track_w = max(float(track["bbox"][2] - track["bbox"][0]), 1.0)
    track_h = max(float(track["bbox"][3] - track["bbox"][1]), 1.0)
    norm = max(float(np.hypot(track_w, track_h)), 1.0)
    center_dist = float(np.linalg.norm(track_center - cand_center)) / norm
    if bbox_iou < min_iou and center_dist > max_center_dist:
        return None
    return bbox_iou - 0.5 * center_dist


def initialize_track(candidate, track_id):
    quat = rotation_matrix_to_quaternion(candidate["R"])
    return {
        "track_id": track_id,
        "obj_id": int(candidate["obj_id"]),
        "obj_name": candidate["obj_name"],
        "score": float(candidate.get("score", 1.0)),
        "bbox": candidate["bbox"].copy(),
        "raw_R": candidate["R"].copy(),
        "raw_t": candidate["t"].copy(),
        "smooth_q": quat.copy(),
        "smooth_R": candidate["R"].copy(),
        "smooth_t": candidate["t"].copy(),
        "vertices": candidate["vertices"],
        "hits": 1,
        "missed": 0,
        "age": 1,
        "last_update_frame": -1,
        "static_counter": 0,
        "pending_twist_q": None,
        "pending_twist_count": 0,
    }


def stabilize_static_mug_rotation(track, raw_R, raw_t, args, metrics):
    translation_jump = float(np.linalg.norm(raw_t - track["raw_t"]))
    rotation_jump_to_prev = rotation_angle_deg(track["smooth_R"], raw_R)

    is_near_static = (
        translation_jump <= float(args.mug_static_translation_thr)
        and rotation_jump_to_prev <= float(args.mug_static_rotation_thr_deg)
    )
    if is_near_static:
        track["static_counter"] += 1
    else:
        track["static_counter"] = 0
        track["pending_twist_q"] = None
        track["pending_twist_count"] = 0

    if track["static_counter"] < int(args.mug_static_min_updates):
        return raw_R

    axis = axis_name_to_vector(args.mug_symmetry_axis)
    q_rel = rotation_matrix_to_quaternion(track["smooth_R"].T @ raw_R)
    swing_q, twist_q = decompose_swing_twist(q_rel, axis)
    twist_jump_deg = quaternion_angle_deg(twist_q)

    if twist_jump_deg <= float(args.mug_static_freeze_max_jump_deg):
        track["pending_twist_q"] = None
        track["pending_twist_count"] = 0
        return raw_R

    accepted_rel_R = quaternion_to_rotation_matrix(swing_q)
    accepted_R = (track["smooth_R"] @ accepted_rel_R).astype(np.float32)

    if track["pending_twist_q"] is None:
        track["pending_twist_q"] = twist_q.copy()
        track["pending_twist_count"] = 1
        metrics["mug_rotation_freezes"] += 1
        return accepted_R

    confirmation_angle = quaternion_angle_deg(
        quaternion_multiply(quaternion_conjugate(track["pending_twist_q"]), twist_q)
    )
    if confirmation_angle <= float(args.mug_confirmation_angle_thr_deg):
        track["pending_twist_q"] = slerp_quaternion(track["pending_twist_q"], twist_q, 0.5)
        track["pending_twist_count"] += 1
    else:
        track["pending_twist_q"] = twist_q.copy()
        track["pending_twist_count"] = 1
        metrics["mug_rotation_freezes"] += 1
        return accepted_R

    if track["pending_twist_count"] >= int(args.mug_rotation_confirmation_frames):
        accepted_full_q = quaternion_multiply(swing_q, track["pending_twist_q"])
        accepted_full_R = (track["smooth_R"] @ quaternion_to_rotation_matrix(accepted_full_q)).astype(np.float32)
        track["pending_twist_q"] = None
        track["pending_twist_count"] = 0
        metrics["mug_rotation_unlocks"] += 1
        return accepted_full_R

    metrics["mug_rotation_freezes"] += 1
    return accepted_R


def update_track(track, candidate, translation_alpha, rotation_alpha, args=None, metrics=None):
    prev_raw_R = track["raw_R"].copy()
    prev_raw_t = track["raw_t"].copy()
    prev_smooth_R = track["smooth_R"].copy()
    prev_smooth_t = track["smooth_t"].copy()

    raw_R = candidate["R"].copy()
    raw_t = candidate["t"].copy()
    if args is not None and metrics is not None and int(candidate["obj_id"]) == int(args.mug_obj_id):
        raw_R = stabilize_static_mug_rotation(track, raw_R, raw_t, args, metrics)
    if args is not None and int(candidate["obj_id"]) == int(getattr(args, "orange_obj_id", -1)):
        if bool(getattr(args, "orange_freeze_rotation", False)):
            raw_R = track["smooth_R"].copy()
    raw_quat = rotation_matrix_to_quaternion(raw_R)
    smooth_t = (
        translation_alpha * raw_t + (1.0 - translation_alpha) * track["smooth_t"]
    ).astype(np.float32)
    smooth_q = slerp_quaternion(track["smooth_q"], raw_quat, rotation_alpha)
    smooth_R = quaternion_to_rotation_matrix(smooth_q)

    track["bbox"] = candidate["bbox"].copy()
    track["score"] = float(candidate.get("score", track.get("score", 1.0)))
    track["raw_R"] = raw_R
    track["raw_t"] = raw_t
    track["smooth_q"] = smooth_q
    track["smooth_R"] = smooth_R
    track["smooth_t"] = smooth_t
    track["obj_name"] = candidate["obj_name"]
    track["vertices"] = candidate["vertices"]
    track["hits"] += 1
    track["missed"] = 0
    track["age"] += 1

    return {
        "raw_translation_jump": float(np.linalg.norm(raw_t - prev_raw_t)),
        "smooth_translation_jump": float(np.linalg.norm(smooth_t - prev_smooth_t)),
        "raw_rotation_jump_deg": rotation_angle_deg(prev_raw_R, raw_R),
        "smooth_rotation_jump_deg": rotation_angle_deg(prev_smooth_R, smooth_R),
    }


def update_metric_bucket(metrics, prefix, raw_t_jump, smooth_t_jump, raw_r_jump_deg, smooth_r_jump_deg):
    metrics[f"{prefix}_count"] += 1
    metrics[f"{prefix}_raw_translation_jump_sum"] += raw_t_jump
    metrics[f"{prefix}_smooth_translation_jump_sum"] += smooth_t_jump
    metrics[f"{prefix}_raw_rotation_jump_deg_sum"] += raw_r_jump_deg
    metrics[f"{prefix}_smooth_rotation_jump_deg_sum"] += smooth_r_jump_deg


def update_tracks(tracks, candidates, next_track_id, args, metrics):
    match_candidates = []
    for track_idx, track in enumerate(tracks):
        for cand_idx, candidate in enumerate(candidates):
            score = compute_track_match_score(
                track,
                candidate,
                min_iou=float(args.track_min_iou),
                max_center_dist=float(args.track_max_center_dist),
            )
            if score is None:
                continue
            match_candidates.append((score, track_idx, cand_idx))

    match_candidates.sort(key=lambda item: item[0], reverse=True)
    matched_tracks = set()
    matched_candidates = set()
    matches = []
    for _, track_idx, cand_idx in match_candidates:
        if track_idx in matched_tracks or cand_idx in matched_candidates:
            continue
        matched_tracks.add(track_idx)
        matched_candidates.add(cand_idx)
        matches.append((track_idx, cand_idx))

    for track_idx, cand_idx in matches:
        candidate = candidates[cand_idx]
        if int(candidate["obj_id"]) == int(args.mug_obj_id):
            candidate, corrected = maybe_stabilize_mug_candidate(tracks[track_idx], candidate, args)
            candidates[cand_idx] = candidate
            if corrected:
                metrics["mug_symmetry_corrections"] += 1

        translation_alpha = float(args.translation_ema_alpha)
        rotation_alpha = float(args.rotation_slerp_alpha)
        if int(candidate["obj_id"]) == int(args.mug_obj_id):
            translation_alpha = float(args.mug_translation_ema_alpha)
            rotation_alpha = float(args.mug_rotation_slerp_alpha)
        if int(candidate["obj_id"]) == int(getattr(args, "orange_obj_id", -1)):
            translation_alpha = float(getattr(args, "orange_translation_ema_alpha", translation_alpha))
            rotation_alpha = float(getattr(args, "orange_rotation_slerp_alpha", rotation_alpha))
        translation_alpha = float(
            getattr(args, "translation_ema_overrides", {}).get(
                int(candidate["obj_id"]), translation_alpha
            )
        )
        rotation_alpha = float(
            getattr(args, "rotation_slerp_overrides", {}).get(
                int(candidate["obj_id"]), rotation_alpha
            )
        )
        jump_stats = update_track(
            tracks[track_idx],
            candidate,
            translation_alpha=translation_alpha,
            rotation_alpha=rotation_alpha,
            args=args,
            metrics=metrics,
        )
        metrics["matched_updates"] += 1
        update_metric_bucket(
            metrics,
            prefix="all",
            raw_t_jump=jump_stats["raw_translation_jump"],
            smooth_t_jump=jump_stats["smooth_translation_jump"],
            raw_r_jump_deg=jump_stats["raw_rotation_jump_deg"],
            smooth_r_jump_deg=jump_stats["smooth_rotation_jump_deg"],
        )
        is_static = (
            jump_stats["raw_translation_jump"] <= float(args.static_translation_thr)
            and jump_stats["raw_rotation_jump_deg"] <= float(args.static_rotation_thr_deg)
        )
        prefix = "static" if is_static else "motion"
        update_metric_bucket(
            metrics,
            prefix=prefix,
            raw_t_jump=jump_stats["raw_translation_jump"],
            smooth_t_jump=jump_stats["smooth_translation_jump"],
            raw_r_jump_deg=jump_stats["raw_rotation_jump_deg"],
            smooth_r_jump_deg=jump_stats["smooth_rotation_jump_deg"],
        )

    new_tracks = []
    for idx, track in enumerate(tracks):
        if idx not in matched_tracks:
            track["missed"] += 1
            track["age"] += 1
        if track["missed"] <= int(args.track_max_missed):
            new_tracks.append(track)
        else:
            metrics["dropped_tracks"] += 1

    for cand_idx, candidate in enumerate(candidates):
        if cand_idx in matched_candidates:
            continue
        new_track = initialize_track(candidate, next_track_id)
        next_track_id += 1
        new_tracks.append(new_track)
        metrics["created_tracks"] += 1

    return new_tracks, next_track_id


def get_display_tracks(tracks, hold_frames, min_hits):
    display_tracks = []
    for track in tracks:
        if track["hits"] < int(min_hits):
            continue
        if track["missed"] > int(hold_frames):
            continue
        display_tracks.append(track)
    return display_tracks


def start_realsense_pipeline(rs, bag_path, width, height, fps):
    """Start .bag playback with a robust fallback for unknown stream profiles."""
    pipeline = rs.pipeline()

    # First try: explicit stream request (fast path when profile matches exactly).
    config = rs.config()
    rs.config.enable_device_from_file(config, bag_path, repeat_playback=False)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    try:
        profile = pipeline.start(config)
        return pipeline, profile
    except RuntimeError as exc:
        msg = str(exc)
        if "Couldn't resolve requests" not in msg:
            raise
        print(
            "⚠️ Requested stream profile is not available in this .bag "
            f"(requested {width}x{height}@{fps}). Falling back to recorded profile."
        )

    # Fallback: let RealSense use the exact stream profiles embedded in the bag.
    fallback_config = rs.config()
    rs.config.enable_device_from_file(fallback_config, bag_path, repeat_playback=False)
    profile = pipeline.start(fallback_config)
    return pipeline, profile


def start_realsense_live_pipeline(rs, width, height, fps):
    """Start a connected RealSense camera for low-latency live inference."""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    try:
        return pipeline, pipeline.start(config)
    except RuntimeError as exc:
        if "Couldn't resolve requests" not in str(exc):
            raise
        print(
            "Requested live stream profile is unavailable "
            f"({width}x{height}@{fps}); using the device default profile.",
            flush=True,
        )

    fallback_pipeline = rs.pipeline()
    return fallback_pipeline, fallback_pipeline.start(rs.config())


def ensure_bag_has_frames(pipeline, align, require_depth, max_attempts=5, timeout_ms=3000):
    """Fail fast if no usable startup frames can be read."""
    for _ in range(max_attempts):
        try:
            frames = pipeline.wait_for_frames(timeout_ms=timeout_ms)
        except RuntimeError as exc:
            if "Frame didn't arrive within" in str(exc):
                continue
            raise
        if align is not None:
            frames = align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if color_frame and (depth_frame or not require_depth):
            return
    if require_depth:
        raise RuntimeError(
            "No color+depth frames received during startup. "
            "This bag may not contain both streams."
        )
    raise RuntimeError(
        "No color frames received during startup. This file may not be a RealSense-recorded .bag."
    )


def main():
    args = parse_args()
    bag_path = resolve_bag_path(args.bag)
    print(f"ℹ️ Using bag file: {bag_path}")
    resolved_paths = resolve_model_paths(args)
    validate_runtime_paths(args, resolved_paths)

    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise ImportError(
            "pyrealsense2 is not installed in this environment. "
            "Install it first, e.g. `pip install pyrealsense2` "
            "or use Intel RealSense packages for your distro."
        ) from exc

    pipeline, profile = start_realsense_pipeline(rs, bag_path, args.width, args.height, args.fps)
    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    color_intr = color_stream.get_intrinsics()
    color_format = color_stream.format()
    color_is_rgb = color_format == rs.format.rgb8
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    stream_w = int(color_intr.width)
    stream_h = int(color_intr.height)

    if args.save_frames_dir:
        os.makedirs(args.save_frames_dir, exist_ok=True)

    temp_camera_json = None
    if args.camera_json is None:
        tmp_cam = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        tmp_cam.write(
            '{"fx": %.8f, "fy": %.8f, "cx": %.8f, "cy": %.8f, "depth_scale": %.8f}'
            % (color_intr.fx, color_intr.fy, color_intr.ppx, color_intr.ppy, depth_scale)
        )
        tmp_cam.flush()
        camera_json_path = tmp_cam.name
        temp_camera_json = camera_json_path
        tmp_cam.close()
    else:
        camera_json_path = args.camera_json

    playback = profile.get_device().as_playback()
    playback.set_real_time(False)  # process each frame without dropping
    streams = profile.get_streams()
    has_depth_stream = any(s.stream_type() == rs.stream.depth for s in streams)
    if args.require_depth and not has_depth_stream:
        raise RuntimeError(
            "Depth stream not found in the bag profile, but --require-depth was provided."
        )
    align = rs.align(rs.stream.color) if has_depth_stream else None
    ensure_bag_has_frames(
        pipeline,
        align,
        require_depth=args.require_depth,
        max_attempts=5,
        timeout_ms=3000,
    )

    yolo_predictor = YoloPredictor(
        exp_name="yolox-x",
        config_file_path=resolved_paths["yolo_config"],
        ckpt_file_path=resolved_paths["yolo_ckpt"],
        fuse=True,
        fp16=False,
    )
    yolo_predictor.cfg.conf_thr = float(args.det_score_thr)
    yolo_predictor.cfg.nms_thr = float(args.det_nms_thr)
    gdrn_predictor = GdrnPredictor(
        config_file_path=resolved_paths["gdrn_config"],
        ckpt_file_path=resolved_paths["gdrn_ckpt"],
        camera_json_path=camera_json_path,
        path_to_obj_models=args.models_dir,
    )
    custom_obj_ids = parse_obj_ids(args.obj_ids)
    if custom_obj_ids is not None:
        gdrn_predictor.objs = {obj_id: f"obj_{obj_id:06d}" for obj_id in custom_obj_ids}
        gdrn_predictor.cls_names = [gdrn_predictor.objs[i] for i in custom_obj_ids]
        gdrn_predictor.obj_ids = custom_obj_ids
        gdrn_predictor.extents = gdrn_predictor._get_extents()
    mesh_vertices_cache = build_mesh_vertex_cache(args.models_dir, gdrn_predictor.obj_ids)

    gdrn_predictor.cam = np.asarray(
        [[color_intr.fx, 0.0, color_intr.ppx], [0.0, color_intr.fy, color_intr.ppy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    gdrn_predictor.depth_scale = float(depth_scale)

    video_writer = None
    if args.save_video:
        save_video_path = args.save_video
    else:
        save_video_path = None
    if save_video_path:
        parent = osp.dirname(save_video_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(save_video_path, fourcc, float(args.fps), (stream_w, stream_h))
        if not video_writer.isOpened():
            raise RuntimeError(f"Failed to open video writer for: {save_video_path}")
        print(f"✅ Saving visualization video to: {save_video_path}")

    print("✅ Live visualization window: realsense_bag_live_inference (press 'q' to quit)")
    if args.save_frames_dir:
        print(f"✅ Saving per-frame images to: {args.save_frames_dir}")

    frame_idx = 0
    processed_frames = 0
    saved_frames = 0
    timeout_count = 0
    startup_timeout_count = 0
    max_startup_timeouts = 5
    max_timeouts = 100
    infer_times = []
    inference_steps = 0
    pose_filter_totals = {
        "num_pose_candidates": 0,
        "num_pose_kept": 0,
        "rejected_missing_mesh": 0,
        "rejected_invalid_projection": 0,
        "rejected_growth": 0,
        "rejected_center": 0,
        "rejected_iou": 0,
    }
    tracking_metrics = {
        "created_tracks": 0,
        "dropped_tracks": 0,
        "matched_updates": 0,
        "mug_symmetry_corrections": 0,
        "mug_rotation_freezes": 0,
        "mug_rotation_unlocks": 0,
        "all_count": 0,
        "all_raw_translation_jump_sum": 0.0,
        "all_smooth_translation_jump_sum": 0.0,
        "all_raw_rotation_jump_deg_sum": 0.0,
        "all_smooth_rotation_jump_deg_sum": 0.0,
        "static_count": 0,
        "static_raw_translation_jump_sum": 0.0,
        "static_smooth_translation_jump_sum": 0.0,
        "static_raw_rotation_jump_deg_sum": 0.0,
        "static_smooth_rotation_jump_deg_sum": 0.0,
        "motion_count": 0,
        "motion_raw_translation_jump_sum": 0.0,
        "motion_smooth_translation_jump_sum": 0.0,
        "motion_raw_rotation_jump_deg_sum": 0.0,
        "motion_smooth_rotation_jump_deg_sum": 0.0,
    }
    tracks = []
    next_track_id = 0
    try:
        try:
            while True:
                try:
                    frames = pipeline.wait_for_frames(timeout_ms=3000)
                except RuntimeError as exc:
                    msg = str(exc)
                    # Timeouts can happen transiently; don't stop immediately.
                    if "Frame didn't arrive within" in msg:
                        timeout_count += 1
                        if processed_frames == 0:
                            startup_timeout_count += 1
                            if startup_timeout_count >= max_startup_timeouts:
                                if args.require_depth:
                                    print(
                                        "❌ No color+depth frames received during startup. "
                                        "This bag may not contain both streams."
                                    )
                                else:
                                    print(
                                        "❌ No color frames received during startup. "
                                        "This file may not be a RealSense-recorded .bag."
                                    )
                                break
                        elif timeout_count >= max_timeouts:
                            print(f"⚠️ Stopping frame loop after {timeout_count} consecutive timeouts.")
                            break
                        continue
                    print(f"⚠️ Stopping frame loop: {msg}")
                    break

                timeout_count = 0
                startup_timeout_count = 0

                if align is not None:
                    frames = align.process(frames)
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame:
                    continue
                if args.require_depth and not depth_frame:
                    continue

                frame_idx += 1
                processed_frames += 1
                color = np.asanyarray(color_frame.get_data())
                if color_is_rgb:
                    color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
                depth = np.asanyarray(depth_frame.get_data()) if depth_frame else None

                vis = color.copy()
                rejected_pose_count = 0
                if frame_idx % args.frame_step == 0:
                    inference_steps += 1
                    t0 = time.time()
                    det_raw = run_yolo_inference(
                        yolo_predictor,
                        color,
                        class_agnostic_nms=bool(args.det_class_agnostic_nms),
                        keep_single_instance=bool(args.det_keep_single_instance),
                    )
                    det_out = filter_yolo_outputs(
                        yolo_predictor,
                        color,
                        det_raw,
                        score_thr=float(args.det_score_thr),
                        min_box_size=args.min_box_size,
                        max_dets_per_class=int(args.max_dets_per_class),
                    )
                    if det_out is not None and det_out[0] is not None and len(det_out[0]) > 0:
                        data_dict = gdrn_predictor.preprocessing(outputs=det_out, image=color, depth_img=depth)
                        out_dict = gdrn_predictor.inference(data_dict)
                        gdrn_predictor.postprocessing(data_dict, out_dict)
                        t1 = time.time()
                        infer_times.append(t1 - t0)
                        if len(infer_times) > 100:
                            infer_times.pop(0)
                        K = gdrn_predictor.cam
                        filtered_res, pose_filter_stats = filter_pose_results(
                            cur_res_list=data_dict.get("cur_res", []),
                            mesh_vertices_cache=mesh_vertices_cache,
                            K=K,
                            max_growth=float(args.max_pose_box_growth),
                            max_center_offset=float(args.max_pose_center_offset),
                            min_iou=float(args.min_pose_bbox_iou),
                        )
                        for key, value in pose_filter_stats.items():
                            pose_filter_totals[key] += int(value)
                        rejected_pose_count = (
                            pose_filter_stats["rejected_missing_mesh"]
                            + pose_filter_stats["rejected_invalid_projection"]
                            + pose_filter_stats["rejected_growth"]
                            + pose_filter_stats["rejected_center"]
                            + pose_filter_stats["rejected_iou"]
                        )
                        candidates = []
                        for res in filtered_res:
                            candidate = detection_to_candidate(
                                res=res,
                                predictor=gdrn_predictor,
                                mesh_vertices_cache=mesh_vertices_cache,
                                K=K,
                            )
                            if candidate is not None:
                                candidates.append(candidate)

                        tracks, next_track_id = update_tracks(
                            tracks=tracks,
                            candidates=candidates,
                            next_track_id=next_track_id,
                            args=args,
                            metrics=tracking_metrics,
                        )
                    else:
                        infer_times.append(time.time() - t0)
                        for track in tracks:
                            track["missed"] += 1
                            track["age"] += 1
                        tracks = [track for track in tracks if track["missed"] <= int(args.track_max_missed)]

                display_tracks = get_display_tracks(
                    tracks=tracks,
                    hold_frames=int(args.track_hold_frames),
                    min_hits=int(args.track_min_hits),
                )
                for track in display_tracks:
                    vis = draw_pose_hull(
                        vis,
                        K=gdrn_predictor.cam,
                        R=track["smooth_R"],
                        t=track["smooth_t"],
                        vertices=track["vertices"],
                        color=(255, 0, 0),
                    )
                for idx, track in enumerate(display_tracks):
                    z_m = float(track["smooth_t"][2])
                    cv2.putText(
                        vis,
                        f"{track['obj_name']}#{track['track_id']}: z={z_m:.3f}m",
                        (20, 30 + 22 * idx),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

                if frame_idx % args.frame_step == 0:
                    if rejected_pose_count > 0:
                        cv2.putText(
                            vis,
                            f"filtered poses: {rejected_pose_count}",
                            (20, stream_h - 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2,
                            cv2.LINE_AA,
                        )
                cv2.putText(
                    vis,
                    f"tracks: {len(display_tracks)} active / {len(tracks)} total",
                    (20, stream_h - 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                avg_ms = (1000 * np.mean(infer_times)) if infer_times else 0.0
                est_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0
                cv2.putText(
                    vis,
                    f"frame={frame_idx} infer={avg_ms:.1f} ms (~{est_fps:.1f} fps)",
                    (20, stream_h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 165, 255),
                    2,
                    cv2.LINE_AA,
                )
                if not args.no_display:
                    cv2.imshow("realsense_bag_live_inference", vis)
                if video_writer is not None:
                    video_writer.write(vis)
                if args.save_frames_dir:
                    frame_name = f"frame_{frame_idx:06d}.jpg"
                    out_path = osp.join(args.save_frames_dir, frame_name)
                    ok = cv2.imwrite(out_path, vis)
                    if ok:
                        saved_frames += 1
                    else:
                        print(f"⚠️ Failed to write frame: {out_path}")
                if not args.no_display:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
        except KeyboardInterrupt:
            print("⚠️ Interrupted by user (Ctrl+C).")
    finally:
        pipeline.stop()
        if video_writer is not None:
            video_writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        if temp_camera_json is not None and osp.exists(temp_camera_json):
            os.remove(temp_camera_json)
        print(f"ℹ️ Processed frames: {processed_frames}")
        if args.save_frames_dir:
            print(f"ℹ️ Saved frames: {saved_frames} into {args.save_frames_dir}")
        if pose_filter_totals["num_pose_candidates"] > 0:
            print("ℹ️ Pose filter summary:")
            print(f"   candidates: {pose_filter_totals['num_pose_candidates']}")
            print(f"   kept: {pose_filter_totals['num_pose_kept']}")
            print(f"   rejected_invalid_projection: {pose_filter_totals['rejected_invalid_projection']}")
            print(f"   rejected_growth: {pose_filter_totals['rejected_growth']}")
            print(f"   rejected_center: {pose_filter_totals['rejected_center']}")
            print(f"   rejected_iou: {pose_filter_totals['rejected_iou']}")
            print(f"   rejected_missing_mesh: {pose_filter_totals['rejected_missing_mesh']}")
        if inference_steps > 0:
            avg_accepted = pose_filter_totals["num_pose_kept"] / float(inference_steps)
            print("ℹ️ Proxy benchmark summary:")
            print(f"   inference_steps: {inference_steps}")
            print(f"   average_accepted_poses_per_inference_frame: {avg_accepted:.3f}")
            print(f"   created_tracks: {tracking_metrics['created_tracks']}")
            print(f"   dropped_tracks: {tracking_metrics['dropped_tracks']}")
            print(f"   matched_track_updates: {tracking_metrics['matched_updates']}")
            print(f"   mug_symmetry_corrections: {tracking_metrics['mug_symmetry_corrections']}")
            print(f"   mug_rotation_freezes: {tracking_metrics['mug_rotation_freezes']}")
            print(f"   mug_rotation_unlocks: {tracking_metrics['mug_rotation_unlocks']}")
            for prefix in ("all", "static", "motion"):
                count = tracking_metrics[f"{prefix}_count"]
                if count <= 0:
                    continue
                print(f"   {prefix}_samples: {count}")
                print(
                    f"   {prefix}_avg_raw_translation_jump_m: "
                    f"{tracking_metrics[f'{prefix}_raw_translation_jump_sum'] / float(count):.6f}"
                )
                print(
                    f"   {prefix}_avg_smooth_translation_jump_m: "
                    f"{tracking_metrics[f'{prefix}_smooth_translation_jump_sum'] / float(count):.6f}"
                )
                print(
                    f"   {prefix}_avg_raw_rotation_jump_deg: "
                    f"{tracking_metrics[f'{prefix}_raw_rotation_jump_deg_sum'] / float(count):.4f}"
                )
                print(
                    f"   {prefix}_avg_smooth_rotation_jump_deg: "
                    f"{tracking_metrics[f'{prefix}_smooth_rotation_jump_deg_sum'] / float(count):.4f}"
                )
        if processed_frames == 0:
            if args.require_depth:
                print("❌ No frames were processed from the .bag file. Check if the bag contains color+depth streams.")
            else:
                print("❌ No frames were processed from the .bag file. Check if the bag contains a color stream.")


if __name__ == "__main__":
    main()
