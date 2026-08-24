import argparse
import json
import os
import os.path as osp
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "core"))


DEFAULT_YOLO_CONFIG = ROOT_DIR / (
    "configs/yolox/bop_pbr/"
    "yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_pbr_ycbv_bop_test.py"
)
DEFAULT_YOLO_CKPT = ROOT_DIR / (
    "output/yolox/bop_pbr/"
    "yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_pbr_ycbv_bop_test/model_final.pth"
)
DEFAULT_BAG = ROOT_DIR / "my_test_scene/rosbags/20260421_172439.bag"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export YOLO detections from a RealSense bag with frame names matching CVAT COCO annotations."
    )
    parser.add_argument("--bag", default=str(DEFAULT_BAG), help="Path to 20260421_172439.bag.")
    parser.add_argument("--annotations", default=str(ROOT_DIR / "annotations.json"), help="CVAT COCO annotations JSON.")
    parser.add_argument(
        "--frame-count",
        type=int,
        default=None,
        help="Optional number of annotation frames to use from the start, e.g. 1237 uses frame_000000..frame_001236.",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT_DIR / "my_test_scene/detections_20260421_172439_metrics.json"),
        help="Output metrics-ready detection JSON.",
    )
    parser.add_argument("--yolo-config", default=str(DEFAULT_YOLO_CONFIG), help="YOLOX config path.")
    parser.add_argument("--yolo-ckpt", default=str(DEFAULT_YOLO_CKPT), help="YOLOX checkpoint path.")
    parser.add_argument("--width", type=int, default=1280, help="Requested color stream width.")
    parser.add_argument("--height", type=int, default=720, help="Requested color stream height.")
    parser.add_argument("--fps", type=int, default=30, help="Requested stream FPS.")
    parser.add_argument("--det-score-thr", type=float, default=0.6, help="Detection score threshold.")
    parser.add_argument("--det-nms-thr", type=float, default=0.45, help="NMS threshold.")
    parser.add_argument("--min-box-size", type=float, default=20.0, help="Minimum bbox width/height in pixels.")
    parser.add_argument(
        "--max-dets-per-class",
        type=int,
        default=0,
        help="Optional cap after filtering. 0 keeps all detections per class.",
    )
    parser.add_argument(
        "--det-class-agnostic-nms",
        action="store_true",
        help="Use one NMS pool across all classes.",
    )
    parser.add_argument(
        "--det-keep-single-instance",
        action="store_true",
        help="Keep only the best detection per class.",
    )
    parser.add_argument(
        "--save-rgb-dir",
        default=None,
        help="Optional directory to save raw RGB/BGR frames with the same CVAT names.",
    )
    return parser.parse_args()


def load_annotation_frame_names(path):
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        data = data[0]
    if not isinstance(data, dict) or "images" not in data:
        raise ValueError(f"Invalid COCO annotation file: {path}")

    images = sorted(data["images"], key=lambda item: int(item["id"]))
    return [img["file_name"] for img in images]


def validate_path(path, label):
    if not osp.exists(path):
        raise FileNotFoundError(f"{label} not found: {path}")


def start_pipeline(rs, bag_path, width, height, fps):
    pipeline = rs.pipeline()
    config = rs.config()
    rs.config.enable_device_from_file(config, bag_path, repeat_playback=False)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    try:
        profile = pipeline.start(config)
        profile.get_device().as_playback().set_real_time(False)
        return pipeline, profile
    except RuntimeError as exc:
        print(f"Warning: requested stream profile failed ({exc}). Falling back to bag native profile.")
        fallback = rs.config()
        rs.config.enable_device_from_file(fallback, bag_path, repeat_playback=False)
        profile = pipeline.start(fallback)
        profile.get_device().as_playback().set_real_time(False)
        return pipeline, profile


def detections_to_metrics_rows(det_out):
    if det_out is None or len(det_out) == 0 or det_out[0] is None:
        return []
    rows = []
    for det in det_out[0].detach().cpu().numpy():
        x1, y1, x2, y2 = [float(v) for v in det[:4]]
        score = float(det[4] * det[5])
        cls_id = int(det[6])
        obj_id = cls_id + 1
        rows.append([x1, y1, x2 - x1, y2 - y1, obj_id, score])
    return rows


def main():
    args = parse_args()
    import cv2
    import numpy as np
    from core.gdrn_modeling.demo.predictor_yolo import YoloPredictor
    from video_inference import filter_yolo_outputs, run_yolo_inference

    validate_path(args.bag, "--bag")
    validate_path(args.annotations, "--annotations")
    validate_path(args.yolo_config, "--yolo-config")
    validate_path(args.yolo_ckpt, "--yolo-ckpt")

    frame_names = load_annotation_frame_names(args.annotations)
    if args.frame_count is not None:
        if args.frame_count <= 0:
            raise ValueError("--frame-count must be > 0")
        frame_names = frame_names[: args.frame_count]
    if not frame_names:
        raise ValueError(f"No images found in annotations: {args.annotations}")
    print(f"Loaded {len(frame_names)} annotation frame names.")
    print(f"First/last annotation frames: {frame_names[0]} / {frame_names[-1]}")

    predictor = YoloPredictor(
        exp_name="yolox-x",
        config_file_path=args.yolo_config,
        ckpt_file_path=args.yolo_ckpt,
        fuse=True,
        fp16=False,
    )
    predictor.cfg.conf_thr = float(args.det_score_thr)
    predictor.cfg.nms_thr = float(args.det_nms_thr)

    import pyrealsense2 as rs

    pipeline, profile = start_pipeline(rs, args.bag, args.width, args.height, args.fps)
    color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    color_format = color_profile.format()
    color_is_rgb = color_format == rs.format.rgb8

    if args.save_rgb_dir:
        os.makedirs(args.save_rgb_dir, exist_ok=True)
    output = {}
    processed = 0

    try:
        while processed < len(frame_names):
            try:
                frames = pipeline.wait_for_frames(timeout_ms=3000)
            except RuntimeError as exc:
                print(f"Stopping before all annotation frames were processed: {exc}")
                break

            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            frame_name = frame_names[processed]
            color = np.asanyarray(color_frame.get_data())
            if color_is_rgb:
                color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)

            det_raw = run_yolo_inference(
                predictor,
                color,
                class_agnostic_nms=bool(args.det_class_agnostic_nms),
                keep_single_instance=bool(args.det_keep_single_instance),
            )
            det_out = filter_yolo_outputs(
                predictor,
                color,
                det_raw,
                score_thr=float(args.det_score_thr),
                min_box_size=float(args.min_box_size),
                max_dets_per_class=int(args.max_dets_per_class),
            )
            output[frame_name] = detections_to_metrics_rows(det_out)

            if args.save_rgb_dir:
                cv2.imwrite(osp.join(args.save_rgb_dir, frame_name), color)

            processed += 1
            if processed % 50 == 0 or processed == len(frame_names):
                print(f"Processed {processed}/{len(frame_names)} frames")
    finally:
        pipeline.stop()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(output, f, indent=2)

    total_dets = sum(len(rows) for rows in output.values())
    print(f"Saved {len(output)} frames and {total_dets} detections to: {output_path}")
    if len(output) != len(frame_names):
        print(
            "Warning: output frame count does not match annotations. "
            f"Expected {len(frame_names)}, got {len(output)}."
        )


if __name__ == "__main__":
    main()
