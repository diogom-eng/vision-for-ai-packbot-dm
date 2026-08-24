import argparse
import json
import re
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Convert {frame_name: [[x,y,w,h,obj_id,score], ...]} detections "
            "to the GDRN/BOP bbox format {scene_id/im_id: [{bbox_est,obj_id,score,time}, ...]}."
        )
    )
    parser.add_argument("--input", required=True, help="Frame-keyed detector JSON.")
    parser.add_argument("--output", required=True, help="Output GDRN bbox JSON.")
    parser.add_argument("--scene-id", type=int, default=1, help="Scene id for the output keys.")
    parser.add_argument(
        "--frame-offset",
        type=int,
        default=0,
        help="Value added to the frame number to produce im_id.",
    )
    parser.add_argument(
        "--one-based",
        action="store_true",
        help="Shortcut for --frame-offset 1, useful when scene_gt starts at image id 1.",
    )
    return parser.parse_args()


def frame_number(file_name):
    stem = Path(file_name).stem
    match = re.search(r"(\d+)$", stem)
    if not match:
        raise ValueError(f"Could not extract frame number from: {file_name}")
    return int(match.group(1))


def main():
    args = parse_args()
    offset = 1 if args.one_based else args.frame_offset

    with open(args.input, "r") as f:
        frame_dets = json.load(f)
    if not isinstance(frame_dets, dict):
        raise ValueError("Input must be a dict keyed by frame name.")

    out = {}
    for frame_name in sorted(frame_dets, key=frame_number):
        im_id = frame_number(frame_name) + offset
        scene_im_id = f"{args.scene_id}/{im_id}"
        rows = []
        for det in frame_dets[frame_name]:
            if len(det) < 5:
                continue
            x, y, w, h = [float(v) for v in det[:4]]
            if w <= 0.0 or h <= 0.0:
                continue
            rows.append(
                {
                    "bbox_est": [x, y, w, h],
                    "obj_id": int(det[4]),
                    "score": float(det[5]) if len(det) >= 6 else 1.0,
                    "time": float(det[6]) if len(det) >= 7 else 0.0,
                }
            )
        out[scene_im_id] = rows

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {len(out)} frames to {output_path}")


if __name__ == "__main__":
    main()
