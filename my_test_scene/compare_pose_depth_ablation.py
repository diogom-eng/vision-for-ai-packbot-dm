"""Compare direct GDRN and depth-assisted diagnostic JSON outputs."""

import argparse
from collections import defaultdict
import json
import math
import os

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser("Compare pose depth-ablation summaries")
    parser.add_argument("--direct", dest="direct_json", required=True)
    parser.add_argument("--depth", dest="depth_json", required=True)
    parser.add_argument("--output", default=None, help="Optional Markdown output path.")
    return parser.parse_args()


def load_result(path):
    with open(path) as f:
        data = json.load(f)
    if "metadata" not in data or "custom_objects" not in data:
        raise ValueError(f"Not a pose-ablation result: {path}")
    return data


def median(summary):
    if not summary:
        return None
    return float(summary["median"])


def fmt(value, suffix="", digits=2):
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:.{digits}f}{suffix}"


def scale_error(value):
    if value is None or value <= 0:
        return None
    return abs(math.log(value))


def pair_pose_changes(direct_poses, depth_poses):
    direct_by_key = defaultdict(list)
    depth_by_key = defaultdict(list)
    for pose in direct_poses:
        direct_by_key[(int(pose["frame_id"]), int(pose["obj_id"]))].append(pose)
    for pose in depth_poses:
        depth_by_key[(int(pose["frame_id"]), int(pose["obj_id"]))].append(pose)

    deltas_by_obj = defaultdict(list)
    for key, direct_group in direct_by_key.items():
        available = list(depth_by_key.get(key, []))
        for direct_pose in direct_group:
            if not available:
                break
            direct_bbox = np.asarray(direct_pose["bbox_est"], dtype=np.float64)
            match_idx = min(
                range(len(available)),
                key=lambda idx: float(
                    np.linalg.norm(
                        np.asarray(available[idx]["bbox_est"], dtype=np.float64)
                        - direct_bbox
                    )
                ),
            )
            depth_pose = available.pop(match_idx)
            delta = float(
                np.linalg.norm(
                    np.asarray(depth_pose["t"], dtype=np.float64)
                    - np.asarray(direct_pose["t"], dtype=np.float64)
                )
            )
            deltas_by_obj[int(key[1])].append(delta)
    return deltas_by_obj


def build_report(direct, depth):
    direct_meta = direct["metadata"]
    depth_meta = depth["metadata"]
    depth_mode = depth_meta.get("pose_mode", depth_meta.get("depth_refine", "unknown"))
    if os.path.abspath(direct_meta["bag"]) != os.path.abspath(depth_meta["bag"]):
        raise ValueError("The result files were produced from different rosbags.")
    if direct_meta["processed_frames"] != depth_meta["processed_frames"]:
        raise ValueError("The result files have different processed-frame counts.")
    if direct_meta.get("start_frame", 0) != depth_meta.get("start_frame", 0):
        raise ValueError("The result files have different start frames.")

    pose_changes = pair_pose_changes(direct.get("poses", []), depth.get("poses", []))

    lines = [
        "# Direct GDRN vs Depth-Assisted Pose",
        "",
        f"- Bag: `{direct_meta['bag']}`",
        f"- Frame window: {direct_meta.get('start_frame', 0)} + {direct_meta['processed_frames']} frames",
        f"- Frames: {direct_meta['processed_frames']}",
        f"- Detection threshold: {direct_meta['det_score_threshold']:.2f}",
        f"- Depth mode: `{depth_mode}`",
        "- This is a geometric diagnostic, not pose accuracy: no 6D ground truth is used.",
        "",
        "| Object | Poses direct | Poses depth | Depth changed | Median Δt | Scale direct | Scale depth | Center direct | Center depth | z direct | z depth |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    object_ids = sorted(
        set(direct["custom_objects"]) | set(depth["custom_objects"]),
        key=int,
    )
    improved_scale = 0
    compared_scale = 0
    for obj_id in object_ids:
        direct_obj = direct["custom_objects"].get(obj_id, {})
        depth_obj = depth["custom_objects"].get(obj_id, {})
        name = direct_obj.get("name") or depth_obj.get("name") or obj_id
        direct_scale = median(direct_obj.get("scale_ratio"))
        depth_scale = median(depth_obj.get("scale_ratio"))
        direct_scale_error = scale_error(direct_scale)
        depth_scale_error = scale_error(depth_scale)
        if direct_scale_error is not None and depth_scale_error is not None:
            compared_scale += 1
            improved_scale += int(depth_scale_error < direct_scale_error)
        pose_deltas = np.asarray(pose_changes.get(int(obj_id), []), dtype=np.float64)
        changed_count = int(np.count_nonzero(pose_deltas > 1e-5))
        changed_text = f"{changed_count}/{pose_deltas.size}"
        median_delta = float(np.median(pose_deltas)) if pose_deltas.size else None

        lines.append(
            "| "
            + " | ".join(
                [
                    f"{obj_id}:{name}",
                    str(direct_obj.get("poses", 0)),
                    str(depth_obj.get("poses", 0)),
                    changed_text,
                    fmt(median_delta, " m", 3),
                    fmt(direct_scale, "x"),
                    fmt(depth_scale, "x"),
                    fmt(median(direct_obj.get("center_offset"))),
                    fmt(median(depth_obj.get("center_offset"))),
                    fmt(median(direct_obj.get("z_m")), " m", 3),
                    fmt(median(depth_obj.get("z_m")), " m", 3),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            f"Scale consistency moved closer to 1.0 for {improved_scale}/{compared_scale} comparable objects.",
            "",
            "A method should only be considered better after evaluation against real 6D ground truth "
            "with VSD/MSSD/MSPD, rotation error, and translation error.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    report = build_report(load_result(args.direct_json), load_result(args.depth_json))
    print(report, end="")
    if args.output:
        output_dir = os.path.dirname(os.path.abspath(args.output))
        os.makedirs(output_dir, exist_ok=True)
        with open(args.output, "w") as f:
            f.write(report)


if __name__ == "__main__":
    main()
