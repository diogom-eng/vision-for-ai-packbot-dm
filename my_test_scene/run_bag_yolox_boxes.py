"""Run YOLOX detector boxes on a RealSense .bag and save a visualization video."""

import argparse
import os
import os.path as osp
import sys
import time

import cv2
import numpy as np

ROOT_DIR = osp.abspath(osp.join(osp.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.gdrn_modeling.demo.predictor_yolo import YoloPredictor
from video_inference import (
    ensure_bag_has_frames,
    filter_yolo_outputs,
    run_yolo_inference,
    start_realsense_pipeline,
)


YCBV_ORANGE_NAMES = {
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


def parse_args():
    parser = argparse.ArgumentParser("YOLOX detector-box visualization for RealSense .bag files")
    parser.add_argument(
        "--bag",
        default=osp.join(ROOT_DIR, "my_test_scene/rosbags/20260304_161322.bag"),
        help="Path to the RealSense .bag file.",
    )
    parser.add_argument(
        "--yolo-config",
        default=osp.join(
            ROOT_DIR,
            "configs/yolox/bop_pbr/"
            "yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_orange_3000_pbr_ycbv_bop_test.py",
        ),
        help="YOLOX config. Default uses the 22-class orange detector config.",
    )
    parser.add_argument(
        "--yolo-ckpt",
        default=osp.join(
            ROOT_DIR,
            "output/yolox/bop_pbr/"
            "yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_orange_3000_pbr/model_final.pth",
        ),
        help="YOLOX checkpoint. Default uses the orange detector model_final.pth.",
    )
    parser.add_argument(
        "--save-video",
        default=osp.join(ROOT_DIR, "output/orange_detector_boxes_live_vis6.mp4"),
        help="Output .mp4 path.",
    )
    parser.add_argument("--save-frames-dir", default=None, help="Optional directory for per-frame jpgs.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frame-step", type=int, default=1, help="Run detector every N frames.")
    parser.add_argument("--det-score-thr", type=float, default=0.20, help="Score threshold for visual checking.")
    parser.add_argument("--det-nms-thr", type=float, default=0.45)
    parser.add_argument("--min-box-size", type=float, default=10.0)
    parser.add_argument("--max-dets-per-class", type=int, default=0)
    parser.add_argument("--det-class-agnostic-nms", action="store_true")
    parser.add_argument("--det-keep-single-instance", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    return parser.parse_args()


def validate_paths(args):
    for name in ("bag", "yolo_config", "yolo_ckpt"):
        path = getattr(args, name)
        if not osp.exists(path):
            raise FileNotFoundError(f"--{name.replace('_', '-')} not found: {path}")


def draw_yolox_boxes(image, detections):
    orange_seen = False
    orange_best_score = 0.0
    if detections is None or detections[0] is None:
        return image, orange_seen, orange_best_score

    dets = detections[0].detach().cpu().numpy()
    for det in dets:
        x1, y1, x2, y2 = det[:4].astype(np.int32)
        score = float(det[4] * det[5])
        cls_id = int(det[6])
        obj_id = cls_id + 1
        name = YCBV_ORANGE_NAMES.get(obj_id, f"obj_{obj_id:06d}")
        is_orange = obj_id == 22
        color = (0, 140, 255) if is_orange else (0, 255, 0)
        thickness = 3 if is_orange else 2
        if is_orange:
            orange_seen = True
            orange_best_score = max(orange_best_score, score)

        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        label = f"{obj_id}:{name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        y_text = max(0, y1 - th - 8)
        cv2.rectangle(image, (x1, y_text), (min(x1 + tw + 6, image.shape[1] - 1), y_text + th + 6), color, -1)
        cv2.putText(
            image,
            label,
            (x1 + 3, y_text + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return image, orange_seen, orange_best_score


def main():
    args = parse_args()
    validate_paths(args)

    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise ImportError("pyrealsense2 is not installed in this environment.") from exc

    print(f"Using bag: {args.bag}")
    print(f"Using YOLO config: {args.yolo_config}")
    print(f"Using YOLO checkpoint: {args.yolo_ckpt}")

    pipeline, profile = start_realsense_pipeline(rs, args.bag, args.width, args.height, args.fps)
    playback = profile.get_device().as_playback()
    playback.set_real_time(False)

    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    color_intr = color_stream.get_intrinsics()
    color_is_rgb = color_stream.format() == rs.format.rgb8
    stream_w = int(color_intr.width)
    stream_h = int(color_intr.height)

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

    os.makedirs(osp.dirname(args.save_video), exist_ok=True)
    video_writer = cv2.VideoWriter(
        args.save_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args.fps),
        (stream_w, stream_h),
    )
    if not video_writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for: {args.save_video}")
    if args.save_frames_dir:
        os.makedirs(args.save_frames_dir, exist_ok=True)

    frame_idx = 0
    inference_frames = 0
    orange_frames = 0
    orange_best = 0.0
    infer_times = []
    last_det_out = [None]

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
                inference_frames += 1
                t0 = time.time()
                det_raw = run_yolo_inference(
                    yolo_predictor,
                    color,
                    class_agnostic_nms=bool(args.det_class_agnostic_nms),
                    keep_single_instance=bool(args.det_keep_single_instance),
                )
                last_det_out = filter_yolo_outputs(
                    yolo_predictor,
                    color,
                    det_raw,
                    score_thr=float(args.det_score_thr),
                    min_box_size=float(args.min_box_size),
                    max_dets_per_class=int(args.max_dets_per_class),
                )
                infer_times.append(time.time() - t0)
                if len(infer_times) > 100:
                    infer_times.pop(0)

            vis, orange_seen, orange_score = draw_yolox_boxes(vis, last_det_out)
            if orange_seen:
                orange_frames += 1
                orange_best = max(orange_best, orange_score)

            avg_ms = (1000.0 * float(np.mean(infer_times))) if infer_times else 0.0
            cv2.putText(
                vis,
                f"frame={frame_idx} det={avg_ms:.1f}ms orange_frames={orange_frames}",
                (20, stream_h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 165, 255),
                2,
                cv2.LINE_AA,
            )

            video_writer.write(vis)
            if args.save_frames_dir:
                cv2.imwrite(osp.join(args.save_frames_dir, f"frame_{frame_idx:06d}.jpg"), vis)
            if not args.no_display:
                cv2.imshow("yolox_bag_boxes", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        video_writer.release()
        pipeline.stop()
        if not args.no_display:
            cv2.destroyAllWindows()

    print(f"Saved video: {args.save_video}")
    print(f"Processed frames: {frame_idx}")
    print(f"Inference frames: {inference_frames}")
    print(f"Frames with orange detections: {orange_frames}")
    print(f"Best orange score: {orange_best:.4f}")


if __name__ == "__main__":
    main()
