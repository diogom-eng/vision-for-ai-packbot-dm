#!/usr/bin/env python3
"""Extract and validate RealSense stream intrinsics directly from ROS bags."""

import argparse
import datetime as dt
import glob
import json
import math
from pathlib import Path

import pyrealsense2 as rs


def intrinsics_dict(profile) -> dict:
    video = profile.as_video_stream_profile()
    intr = video.get_intrinsics()
    return {
        "width": int(intr.width),
        "height": int(intr.height),
        "fps": int(video.fps()),
        "format": str(video.format()),
        "fx": float(intr.fx),
        "fy": float(intr.fy),
        "cx": float(intr.ppx),
        "cy": float(intr.ppy),
        "K": [
            [float(intr.fx), 0.0, float(intr.ppx)],
            [0.0, float(intr.fy), float(intr.ppy)],
            [0.0, 0.0, 1.0],
        ],
        "distortion_model": str(intr.model),
        "distortion_coefficients": [float(value) for value in intr.coeffs],
    }


def read_bag(path: Path) -> dict:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device_from_file(str(path), repeat_playback=False)
    profile = pipeline.start(config)
    try:
        device = profile.get_device()
        playback = device.as_playback()
        playback.set_real_time(False)
        color = profile.get_stream(rs.stream.color)
        depth = profile.get_stream(rs.stream.depth)
        depth_sensor = device.first_depth_sensor()
        return {
            "bag": str(path.resolve()),
            "color": intrinsics_dict(color),
            "depth": intrinsics_dict(depth),
            "depth_scale_m": float(depth_sensor.get_depth_scale()),
        }
    finally:
        pipeline.stop()


def close(a, b, tolerance: float) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[key], b[key], tolerance) for key in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return math.isclose(float(a), float(b), rel_tol=tolerance, abs_tol=tolerance)
    return a == b


def scaled_profile(native: dict, width: int, height: int) -> dict:
    sx = width / native["width"]
    sy = height / native["height"]
    result = dict(native)
    result.update(
        {
            "width": width,
            "height": height,
            "fx": native["fx"] * sx,
            "fy": native["fy"] * sy,
            "cx": native["cx"] * sx,
            "cy": native["cy"] * sy,
        }
    )
    result["K"] = [
        [result["fx"], 0.0, result["cx"]],
        [0.0, result["fy"], result["cy"]],
        [0.0, 0.0, 1.0],
    ]
    result["source_resolution"] = [native["width"], native["height"]]
    result["scale_xy"] = [sx, sy]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bags", nargs="*", help="Bag paths or glob expressions")
    parser.add_argument("--output", type=Path, default=Path("configs/camera/camera_profile_realsense_lab.json"))
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--render-height", type=int, default=360)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()

    expressions = args.bags or ["my_test_scene/rosbags/**/*.bag"]
    bag_paths = []
    for expression in expressions:
        bag_paths.extend(Path(path) for path in glob.glob(expression, recursive=True))
    bag_paths = sorted({path.resolve() for path in bag_paths if path.is_file()})
    if not bag_paths:
        raise FileNotFoundError("No ROS bags matched the supplied paths")

    samples = []
    for path in bag_paths:
        print(f"Reading {path}")
        samples.append(read_bag(path))

    reference = samples[0]
    comparable_reference = {key: reference[key] for key in ("color", "depth", "depth_scale_m")}
    mismatches = []
    for sample in samples[1:]:
        comparable = {key: sample[key] for key in ("color", "depth", "depth_scale_m")}
        if not close(comparable_reference, comparable, args.tolerance):
            mismatches.append(sample["bag"])
    if mismatches:
        raise ValueError("Camera profiles differ from the first bag: " + ", ".join(mismatches))

    root = Path.cwd().resolve()
    source_bags = []
    for path in bag_paths:
        try:
            source_bags.append(str(path.relative_to(root)))
        except ValueError:
            source_bags.append(str(path))

    document = {
        "schema_version": 1,
        "name": "realsense_lab",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "verified_consistent_bag_count": len(samples),
        "source_bags": source_bags,
        "color_native": reference["color"],
        "depth_native": reference["depth"],
        "depth_scale_m": reference["depth_scale_m"],
        "render_color": scaled_profile(reference["color"], args.render_width, args.render_height),
        "notes": [
            "render_color preserves the native RGB field of view by scaling K with the image resolution",
            "depth must be aligned to color before RGB-D pose correction",
        ],
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote consistent profile from {len(samples)} bags: {output}")


if __name__ == "__main__":
    main()
