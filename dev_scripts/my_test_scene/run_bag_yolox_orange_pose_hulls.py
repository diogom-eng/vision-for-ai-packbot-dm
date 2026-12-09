"""Run 22-class YOLOX + YCBV21/orange GDRN pose inference and draw smoothed convex hulls only."""

import argparse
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
    parser = argparse.ArgumentParser("Smoothed convex-hull pose visualization for YCBV21 + orange")
    parser.add_argument("--bag", default=osp.join(ROOT_DIR, "my_test_scene/rosbags/20260304_161322.bag"))
    parser.add_argument(
        "--yolo-config",
        default=osp.join(
            ROOT_DIR,
            "configs/yolox/bop_pbr/"
            "yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_orange_30000_pbr_safe_ycbv_bop_test.py",
        ),
    )
    parser.add_argument(
        "--yolo-ckpt",
        default=osp.join(
            ROOT_DIR,
            "output/yolox/bop_pbr/"
            "yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_orange_50000_pbr_safe_bs32_workers2/model_final.pth",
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
            "convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_orange/017_orange.py",
        ),
    )
    parser.add_argument(
        "--orange-gdrn-ckpt",
        default=osp.join(
            ROOT_DIR,
            "output/gdrn/ycbvOrangePbrSO/"
            "convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_orange/017_orange/model_final.pth",
        ),
    )
    parser.add_argument("--orange-models-dir", default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv_orange/models"))
    parser.add_argument("--save-video", default=osp.join(ROOT_DIR, "output/full_pipeline_22objects_smoothed_hulls.mp4"))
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

    parser.add_argument("--max-pose-box-growth", type=float, default=0.30)
    parser.add_argument("--max-pose-center-offset", type=float, default=0.25)
    parser.add_argument("--min-pose-bbox-iou", type=float, default=0.10)
    parser.add_argument("--track-min-iou", type=float, default=0.10)
    parser.add_argument("--track-max-center-dist", type=float, default=0.35)
    parser.add_argument("--track-max-missed", type=int, default=3)
    parser.add_argument("--track-min-hits", type=int, default=2)
    parser.add_argument("--track-hold-frames", type=int, default=2)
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
    )
    for name in names:
        path = getattr(args, name)
        if not osp.exists(path):
            raise FileNotFoundError(f"--{name.replace('_', '-')} not found: {path}")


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

    mesh_vertices_cache = build_mesh_vertex_cache(args.ycbv_models_dir, YCBV21_OBJS.keys())
    mesh_vertices_cache.update(build_mesh_vertex_cache(args.orange_models_dir, [ORANGE_OBJ_ID]))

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
                    min_box_size=float(args.min_box_size),
                    max_dets_per_class=int(args.max_dets_per_class),
                )
                candidates = []

                ycbv_det = filter_ycbv21_for_gdrn(det_out)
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

                orange_det = filter_orange_for_gdrn(det_out)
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
                if int(track["obj_id"]) == ORANGE_OBJ_ID:
                    color_hull = (0, 140, 255)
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
