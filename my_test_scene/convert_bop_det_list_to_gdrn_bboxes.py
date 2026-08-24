import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Convert BOP/COCO detector result list entries "
            "({scene_id,image_id/category_id,bbox,score,time}) to the "
            "GDRN test bbox dict format ({scene_id/im_id: [{bbox_est,obj_id,score,time}, ...]})."
        )
    )
    parser.add_argument("--input", required=True, help="Detector result JSON list.")
    parser.add_argument("--output", required=True, help="Output GDRN bbox JSON dict.")
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="Drop detections below this confidence before writing the GDRN bbox file.",
    )
    parser.add_argument(
        "--top-k-per-image",
        type=int,
        default=0,
        help="If > 0, keep only the highest scoring K detections for each scene/image.",
    )
    parser.add_argument(
        "--top-k-per-object",
        type=int,
        default=0,
        help="If > 0, keep only the highest scoring K detections per object for each scene/image.",
    )
    parser.add_argument(
        "--category-id-offset",
        type=int,
        default=None,
        help=(
            "Offset added to category_id when obj_id is absent. "
            "By default this is auto-detected: +1 for zero-based category_id files, otherwise 0."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.input, "r") as f:
        detections = json.load(f)
    if not isinstance(detections, list):
        raise ValueError("Expected input to be a list of detector result dictionaries.")

    if args.category_id_offset is None:
        category_ids = [int(det["category_id"]) for det in detections if "obj_id" not in det and "category_id" in det]
        category_id_offset = 1 if category_ids and min(category_ids) == 0 else 0
    else:
        category_id_offset = args.category_id_offset

    out = {}
    for det in detections:
        score = float(det.get("score", 1.0))
        if score < args.min_score:
            continue
        scene_id = int(det["scene_id"])
        im_id = int(det.get("im_id", det.get("image_id")))
        if "obj_id" in det:
            obj_id = int(det["obj_id"])
        else:
            obj_id = int(det["category_id"]) + category_id_offset
        bbox = [float(v) for v in det["bbox"]]
        time = float(det.get("time", 0.0))
        scene_im_id = f"{scene_id}/{im_id}"
        out.setdefault(scene_im_id, []).append(
            {
                "bbox_est": bbox,
                "obj_id": obj_id,
                "score": score,
                "time": time,
            }
        )

    for scene_im_id, dets in list(out.items()):
        dets.sort(key=lambda det: det["score"], reverse=True)
        if args.top_k_per_object > 0:
            kept = []
            per_obj_counts = {}
            for det in dets:
                obj_id = det["obj_id"]
                count = per_obj_counts.get(obj_id, 0)
                if count >= args.top_k_per_object:
                    continue
                kept.append(det)
                per_obj_counts[obj_id] = count + 1
            dets = kept
        if args.top_k_per_image > 0:
            dets = dets[: args.top_k_per_image]
        out[scene_im_id] = dets

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {len(out)} image keys to {output_path}")


if __name__ == "__main__":
    main()
