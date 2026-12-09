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

import cv2
import numpy as np
import torch
import trimesh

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
    parser.add_argument("--det-score-thr", type=float, default=0.65, help="YOLO detection score threshold.")
    parser.add_argument("--det-nms-thr", type=float, default=0.45, help="YOLO NMS threshold.")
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


def filter_yolo_outputs(yolo_predictor, image, detections, score_thr=0.6, min_box_size=20.0):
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
    needs_rescale = resize_ratio != 1.0 and max_x <= (test_w + 5) and max_y <= (test_h + 5)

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
    pose_filter_totals = {
        "num_pose_candidates": 0,
        "num_pose_kept": 0,
        "rejected_missing_mesh": 0,
        "rejected_invalid_projection": 0,
        "rejected_growth": 0,
        "rejected_center": 0,
        "rejected_iou": 0,
    }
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
                if frame_idx % args.frame_step == 0:
                    t0 = time.time()
                    det_raw = yolo_predictor.inference(color)
                    det_out = filter_yolo_outputs(
                        yolo_predictor,
                        color,
                        det_raw,
                        score_thr=max(float(args.det_score_thr), 0.6),
                        min_box_size=args.min_box_size,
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
                        filtered_poses = {}
                        for res in filtered_res:
                            obj_name = gdrn_predictor.objs.get(int(res["obj_id"]))
                            if obj_name is None:
                                continue
                            pose = np.eye(4, dtype=np.float32)
                            pose[:3, :3] = res["R"]
                            pose[:3, 3] = res["t"]
                            filtered_poses[obj_name] = pose

                        for res in filtered_res:
                            obj_id = int(res["obj_id"])
                            vertices = mesh_vertices_cache.get(obj_id)
                            if vertices is None:
                                continue
                            vis = draw_pose_hull(
                                vis,
                                K=K,
                                R=res["R"],
                                t=res["t"],
                                vertices=vertices,
                                color=(255, 0, 0),
                            )
                        for name, pose in filtered_poses.items():
                            z_m = float(pose[2, 3])
                            cv2.putText(
                                vis,
                                f"{name}: z={z_m:.3f}m",
                                (20, 30 + 22 * list(filtered_poses.keys()).index(name)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 255),
                                2,
                                cv2.LINE_AA,
                            )
                        rejected_pose_count = (
                            pose_filter_stats["rejected_missing_mesh"]
                            + pose_filter_stats["rejected_invalid_projection"]
                            + pose_filter_stats["rejected_growth"]
                            + pose_filter_stats["rejected_center"]
                            + pose_filter_stats["rejected_iou"]
                        )
                        if rejected_pose_count > 0:
                            cv2.putText(
                                vis,
                                f"filtered poses: {rejected_pose_count}",
                                (20, stream_h - 50),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 0, 255),
                                2,
                                cv2.LINE_AA,
                            )
                    else:
                        infer_times.append(time.time() - t0)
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
        if processed_frames == 0:
            if args.require_depth:
                print("❌ No frames were processed from the .bag file. Check if the bag contains color+depth streams.")
            else:
                print("❌ No frames were processed from the .bag file. Check if the bag contains a color stream.")


if __name__ == "__main__":
    main()
