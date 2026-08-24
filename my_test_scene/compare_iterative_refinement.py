"""Summarize and visualize sensor-depth baseline versus iterative refinement."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-json", type=Path, required=True)
    parser.add_argument("--refined-json", type=Path, required=True)
    parser.add_argument("--baseline-video", type=Path, default=None)
    parser.add_argument("--refined-video", type=Path, default=None)
    parser.add_argument("--output-report", type=Path, required=True)
    parser.add_argument("--output-video", type=Path, default=None)
    return parser.parse_args()


def load_json(path):
    with path.open() as handle:
        return json.load(handle)


def fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def median(values):
    return float(np.median(values)) if values else None


def build_report(baseline, refined):
    meta = refined["metadata"]
    stats = defaultdict(
        lambda: {
            "attempted": 0,
            "accepted": 0,
            "fallback": 0,
            "rotation": [],
            "translation": [],
            "iou_before": [],
            "iou_after": [],
            "score_gain": [],
            "mask_pixels": [],
            "frame_poses": [],
        }
    )
    for pose in refined.get("poses", []):
        detail = pose.get("iterative_refinement", {})
        status = detail.get("status")
        if status not in ("refined", "refined_ranked", "fallback_gdrn"):
            continue
        obj_id = int(pose["obj_id"])
        stats[obj_id]["attempted"] += 1
        if status in ("refined", "refined_ranked"):
            stats[obj_id]["accepted"] += 1
        else:
            stats[obj_id]["fallback"] += 1
        stats[obj_id]["rotation"].append(float(detail["rotation_delta_deg"]))
        stats[obj_id]["translation"].append(float(detail["translation_delta_m"]))
        stats[obj_id]["iou_before"].append(float(detail["hull_depth_iou_before"]))
        stats[obj_id]["iou_after"].append(float(detail["hull_depth_iou_after"]))
        if "score_gain_over_gdrn" in detail:
            stats[obj_id]["score_gain"].append(
                float(detail["score_gain_over_gdrn"])
            )
        if "depth_mask_pixels" in detail:
            stats[obj_id]["mask_pixels"].append(
                float(detail["depth_mask_pixels"])
            )
        stats[obj_id]["frame_poses"].append(
            (
                int(pose["frame_id"]),
                np.asarray(pose["R_initial"], dtype=np.float64),
                np.asarray(pose["t_initial"], dtype=np.float64),
                np.asarray(pose["R"], dtype=np.float64),
                np.asarray(pose["t"], dtype=np.float64),
            )
        )

    lines = [
        "# Sensor Depth vs Iterative RGB-D Refinement",
        "",
        f"- Bag: `{meta['bag']}`",
        f"- Frame window: {meta.get('start_frame', 0)} + {meta['processed_frames']} frames",
        f"- Initial pose: `{baseline['metadata'].get('pose_mode', 'unknown')}`",
        f"- Refiner checkpoint: `{meta['iterative_refiner_checkpoint']}`",
        f"- Refined IDs: {meta['iterative_refiner_obj_ids']}",
        (
            "- Iterations: "
            f"{meta['iterative_refiner_num_outer_loops']} outer x "
            f"{meta['iterative_refiner_num_inner_loops']} inner; "
            f"{meta['iterative_refiner_num_solver_steps']} solver steps"
        ),
        "- The official YCBV RGB-D checkpoint is used here as a transfer baseline.",
        "- No real 6D ground truth is available: the IoU below is a depth-consistency diagnostic, not pose accuracy.",
        "",
        "| Object ID | Attempts | Accepted | Fallback | Median score gain | Median rotation update | Hull/depth IoU before | Hull/depth IoU after | IoU improved | Temporal ΔR before | Temporal ΔR after |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for obj_id in sorted(stats):
        item = stats[obj_id]
        improvements = np.asarray(item["iou_after"]) > np.asarray(item["iou_before"])
        temporal_before = []
        temporal_after = []
        temporal_translation_before = []
        temporal_translation_after = []
        poses = sorted(item["frame_poses"], key=lambda value: value[0])
        for previous, current in zip(poses, poses[1:]):
            if current[0] != previous[0] + 1:
                continue
            for target, a, b in (
                (temporal_before, previous[1], current[1]),
                (temporal_after, previous[3], current[3]),
            ):
                relative = b @ a.T
                cosine = np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0)
                target.append(float(np.degrees(np.arccos(cosine))))
            temporal_translation_before.append(
                float(np.linalg.norm(current[2] - previous[2]) * 1000.0)
            )
            temporal_translation_after.append(
                float(np.linalg.norm(current[4] - previous[4]) * 1000.0)
            )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(obj_id),
                    str(item["attempted"]),
                    str(item["accepted"]),
                    str(item["fallback"]),
                    fmt(median(item["score_gain"])),
                    f"{fmt(median(item['rotation']), 1)} deg",
                    fmt(median(item["iou_before"])),
                    fmt(median(item["iou_after"])),
                    f"{int(np.count_nonzero(improvements))}/{len(improvements)}",
                    f"{fmt(median(temporal_before), 1)} deg",
                    f"{fmt(median(temporal_after), 1)} deg",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- A large rotation update means the refiner materially changed the GDRN orientation; it does not guarantee that the new orientation is correct.",
            "- Increasing hull/depth IoU indicates better image-depth consistency under the generated observed mask.",
            "- Temporal ΔR and Δt are frame-to-frame changes before any tracking or smoothing; an increase indicates refinement jitter.",
            "- Definitive evaluation requires real 6D GT and ADD(-S), MSSD/MSPD, VSD, rotation error, and translation error.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_side_by_side(baseline_path, refined_path, output_path):
    baseline = cv2.VideoCapture(str(baseline_path))
    refined = cv2.VideoCapture(str(refined_path))
    if not baseline.isOpened() or not refined.isOpened():
        raise RuntimeError("Could not open both comparison videos.")
    width = int(baseline.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(baseline.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(baseline.get(cv2.CAP_PROP_FPS)) or 30.0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width * 2, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open comparison writer: {output_path}")
    try:
        while True:
            ok_a, frame_a = baseline.read()
            ok_b, frame_b = refined.read()
            if not ok_a or not ok_b:
                break
            if frame_b.shape[:2] != frame_a.shape[:2]:
                frame_b = cv2.resize(frame_b, (width, height))
            cv2.putText(
                frame_a,
                "Sensor-depth translation",
                (24, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame_b,
                "Iterative RGB-D refinement",
                (24, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(np.hstack((frame_a, frame_b)))
    finally:
        baseline.release()
        refined.release()
        writer.release()


def main():
    args = parse_args()
    baseline = load_json(args.baseline_json)
    refined = load_json(args.refined_json)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(build_report(baseline, refined))
    print(f"Saved report: {args.output_report}")
    if args.output_video:
        if not args.baseline_video or not args.refined_video:
            raise ValueError("--output-video requires both input video paths.")
        write_side_by_side(
            args.baseline_video,
            args.refined_video,
            args.output_video,
        )
        print(f"Saved side-by-side video: {args.output_video}")


if __name__ == "__main__":
    main()
