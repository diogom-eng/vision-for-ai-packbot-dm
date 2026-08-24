"""Run YOLOX orange detector + orange GDRN pose on a RealSense .bag video."""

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
from lib.pysixd import inout, misc
from video_inference import (
    ensure_bag_has_frames,
    filter_yolo_outputs,
    run_yolo_inference,
    start_realsense_pipeline,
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

YCBV_ORANGE_NAMES = {
    1: "master_chef_can", 2: "cracker_box", 3: "sugar_box", 4: "tomato_soup_can",
    5: "mustard_bottle", 6: "tuna_fish_can", 7: "pudding_box", 8: "gelatin_box",
    9: "potted_meat_can", 10: "banana", 11: "pitcher_base", 12: "bleach_cleanser",
    13: "bowl", 14: "mug", 15: "power_drill", 16: "wood_block", 17: "scissors",
    18: "large_marker", 19: "large_clamp", 20: "extra_large_clamp", 21: "foam_brick",
    22: "orange",
}


def parse_args():
    parser = argparse.ArgumentParser("YOLOX + GDRN orange pose visualization for RealSense .bag files")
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
        "--gdrn-config",
        default=osp.join(
            ROOT_DIR,
            "configs/gdrn/ycbvOrangePbrSO/"
            "convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_orange/017_orange.py",
        ),
    )
    parser.add_argument(
        "--gdrn-ckpt",
        default=osp.join(
            ROOT_DIR,
            "output/gdrn/ycbvOrangePbrSO/"
            "convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_orange/017_orange/model_final.pth",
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
    parser.add_argument(
        "--ycbv-models-dir",
        default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv/models"),
    )
    parser.add_argument(
        "--models-dir",
        default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv_orange/models"),
    )
    parser.add_argument("--save-video", default=osp.join(ROOT_DIR, "output/orange_full_pipeline_live_vis6.mp4"))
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
    parser.add_argument("--gdrn-use-pnp", action="store_true", help="Use PnP from predicted XYZ instead of the direct network pose.")
    parser.add_argument("--pose-box-scale", type=float, default=1.0, help="Visual-only scale for the rendered 3D bbox.")
    parser.add_argument("--no-display", action="store_true")
    return parser.parse_args()


def validate_paths(args):
    for name in ("bag", "yolo_config", "yolo_ckpt", "gdrn_config", "gdrn_ckpt", "models_dir"):
        path = getattr(args, name)
        if not osp.exists(path):
            raise FileNotFoundError(f"--{name.replace('_', '-')} not found: {path}")


def filter_orange_for_gdrn(det_out):
    if det_out is None or det_out[0] is None:
        return None, []
    dets = det_out[0].detach().clone()
    if dets.numel() == 0:
        return None, []
    keep = dets[:, 6].to(torch.long) == ORANGE_CLS_ID
    orange = dets[keep]
    if orange.numel() == 0:
        return None, []
    scores = orange[:, 4] * orange[:, 5]
    order = torch.argsort(scores, descending=True)
    orange = orange[order]
    orange[:, 6] = 0  # orange-only GDRN model: label 0 -> obj_id 22
    return [orange], orange.detach().cpu().numpy()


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


def draw_all_detector_boxes(image, det_out):
    if det_out is None or det_out[0] is None:
        return
    dets = det_out[0].detach().cpu().numpy()
    for det in dets:
        x1, y1, x2, y2 = det[:4].astype(np.int32)
        score = float(det[4] * det[5])
        cls_id = int(det[6])
        obj_id = cls_id + 1
        name = YCBV_ORANGE_NAMES.get(obj_id, f"obj_{obj_id:06d}")
        is_orange = obj_id == ORANGE_OBJ_ID
        color = (0, 140, 255) if is_orange else (0, 255, 0)
        thickness = 3 if is_orange else 2
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        label = f"{obj_id}:{name} {score:.2f}"
        cv2.putText(image, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def make_bbox3d(points):
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    return np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float32,
    )


def load_bboxes(models_dir, obj_ids, vertex_scale):
    bboxes = {}
    for obj_id in obj_ids:
        model = inout.load_ply(osp.join(models_dir, f"obj_{obj_id:06d}.ply"), vertex_scale=vertex_scale)
        bboxes[obj_id] = make_bbox3d(model["pts"])
    return bboxes


def draw_pose(image, pose, K, bbox3d, color=(0, 255, 255)):
    R = pose[:3, :3]
    t = pose[:3, 3]
    pts2d = misc.project_pts(bbox3d, K, R, t).astype(np.int32)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for a, b in edges:
        cv2.line(image, tuple(pts2d[a]), tuple(pts2d[b]), color, 2, cv2.LINE_AA)

    axis_len = max(float(np.linalg.norm(bbox3d.max(axis=0) - bbox3d.min(axis=0))) * 0.35, 0.03)
    axes = np.array([[0, 0, 0], [axis_len, 0, 0], [0, axis_len, 0], [0, 0, axis_len]], dtype=np.float32)
    axis2d = misc.project_pts(axes, K, R, t).astype(np.int32)
    o = tuple(axis2d[0])
    cv2.line(image, o, tuple(axis2d[1]), (0, 0, 255), 3, cv2.LINE_AA)
    cv2.line(image, o, tuple(axis2d[2]), (0, 255, 0), 3, cv2.LINE_AA)
    cv2.line(image, o, tuple(axis2d[3]), (255, 0, 0), 3, cv2.LINE_AA)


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

    streams = profile.get_streams()
    has_depth_stream = any(s.stream_type() == rs.stream.depth for s in streams)
    align = rs.align(rs.stream.color) if has_depth_stream else None
    ensure_bag_has_frames(pipeline, align, require_depth=False, max_attempts=5, timeout_ms=3000)

    print(f"Using bag: {args.bag}")
    print(f"Using YOLO checkpoint: {args.yolo_ckpt}")
    print(f"Using GDRN checkpoint: {args.gdrn_ckpt}")

    yolo_predictor = YoloPredictor(
        exp_name="yolox-x",
        config_file_path=args.yolo_config,
        ckpt_file_path=args.yolo_ckpt,
        fuse=True,
        fp16=False,
    )
    yolo_predictor.cfg.conf_thr = float(args.det_score_thr)
    yolo_predictor.cfg.nms_thr = float(args.det_nms_thr)

    gdrn_predictor = GdrnPredictor(
        config_file_path=args.gdrn_config,
        ckpt_file_path=args.gdrn_ckpt,
        path_to_obj_models=args.models_dir,
        objs={ORANGE_OBJ_ID: "orange"},
        vertex_scale=1.0,
        camera_K=K,
        depth_scale=1.0,
        use_depth_refine=False,
        use_pnp=bool(args.gdrn_use_pnp),
    )
    ycbv_gdrn_predictor = GdrnPredictor(
        config_file_path=args.ycbv_gdrn_config,
        ckpt_file_path=args.ycbv_gdrn_ckpt,
        path_to_obj_models=args.ycbv_models_dir,
        objs=YCBV21_OBJS,
        vertex_scale=0.001,
        camera_K=K,
        depth_scale=1.0,
        use_depth_refine=False,
        use_pnp=False,
    )
    orange_bbox3d = load_bboxes(args.models_dir, [ORANGE_OBJ_ID], vertex_scale=1.0)[ORANGE_OBJ_ID] * float(args.pose_box_scale)
    ycbv_bboxes = load_bboxes(args.ycbv_models_dir, YCBV21_OBJS.keys(), vertex_scale=0.001)

    os.makedirs(osp.dirname(args.save_video), exist_ok=True)
    video_writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (stream_w, stream_h))
    if not video_writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for: {args.save_video}")
    if args.save_frames_dir:
        os.makedirs(args.save_frames_dir, exist_ok=True)

    frame_idx = 0
    pose_frames = 0
    infer_times = []
    last_orange_for_gdrn = None
    last_det_out = None
    last_orange_poses = {}
    last_ycbv_poses = {}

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
            color = np.asanyarray(color_frame.get_data())
            if color_is_rgb:
                color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
            vis = color.copy()

            if frame_idx % int(args.frame_step) == 0:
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
                last_det_out = det_out
                last_orange_for_gdrn, _ = filter_orange_for_gdrn(det_out)
                ycbv_for_gdrn = filter_ycbv21_for_gdrn(det_out)
                last_orange_poses = {}
                last_ycbv_poses = {}
                if ycbv_for_gdrn is not None:
                    ycbv_gdrn_data = ycbv_gdrn_predictor.preprocessing(ycbv_for_gdrn, color)
                    if ycbv_gdrn_data is not None:
                        ycbv_out = ycbv_gdrn_predictor.inference(ycbv_gdrn_data)
                        last_ycbv_poses = ycbv_gdrn_predictor.postprocessing(ycbv_gdrn_data, ycbv_out)
                if last_orange_for_gdrn is not None:
                    gdrn_data = gdrn_predictor.preprocessing(last_orange_for_gdrn, color)
                    if gdrn_data is not None:
                        out = gdrn_predictor.inference(gdrn_data)
                        last_orange_poses = gdrn_predictor.postprocessing(gdrn_data, out)
                        if "orange" in last_orange_poses:
                            pose_frames += 1
                infer_times.append(time.time() - t0)
                if len(infer_times) > 100:
                    infer_times.pop(0)

            draw_all_detector_boxes(vis, last_det_out)
            for obj_id, obj_name in YCBV21_OBJS.items():
                if obj_name in last_ycbv_poses:
                    draw_pose(vis, last_ycbv_poses[obj_name], K, ycbv_bboxes[obj_id], color=(255, 255, 0))
            if "orange" in last_orange_poses:
                draw_pose(vis, last_orange_poses["orange"], K, orange_bbox3d, color=(0, 255, 255))

            avg_ms = (1000.0 * float(np.mean(infer_times))) if infer_times else 0.0
            cv2.putText(vis, f"frame={frame_idx} full={avg_ms:.1f}ms pose_frames={pose_frames}", (20, stream_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2, cv2.LINE_AA)
            video_writer.write(vis)
            if args.save_frames_dir:
                cv2.imwrite(osp.join(args.save_frames_dir, f"frame_{frame_idx:06d}.jpg"), vis)
            if not args.no_display:
                cv2.imshow("orange_yolox_gdrn_pose", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        video_writer.release()
        pipeline.stop()
        if not args.no_display:
            cv2.destroyAllWindows()

    print(f"Saved video: {args.save_video}")
    print(f"Processed frames: {frame_idx}")
    print(f"Frames with orange pose: {pose_frames}")


if __name__ == "__main__":
    main()
