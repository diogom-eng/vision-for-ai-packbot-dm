import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO bbox detections against CVAT COCO 1.0 annotations."
    )
    parser.add_argument("--gt", default="annotations.json", help="CVAT COCO annotations JSON.")
    parser.add_argument(
        "--pred",
        default="my_test_scene/detections_20260421_172439_metrics.json",
        help="Detector JSON: {file_name: [[x, y, w, h, obj_id, optional_score], ...]}.",
    )
    parser.add_argument("--iou", type=float, default=0.50, help="IoU threshold for TP/FP/FN metrics.")
    parser.add_argument(
        "--all-gt-frames",
        action="store_true",
        help="Evaluate all GT frames. Default evaluates only frames that appear in the prediction file.",
    )
    parser.add_argument(
        "--frame-count",
        type=int,
        default=None,
        help="Evaluate only the first N zero-based frames, e.g. 1237 keeps frame_000000..frame_001236.",
    )
    parser.add_argument(
        "--output-matches",
        default=None,
        help="Optional JSON path to save TP/FP/FN match details.",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Print best overlaps ignoring class labels to help debug frame/label alignment.",
    )
    return parser.parse_args()


def frame_key(file_name):
    stem = Path(file_name).stem
    match = re.search(r"(\d+)$", stem)
    if match:
        return int(match.group(1))
    return stem


def xywh_to_xyxy(box):
    x, y, w, h = [float(v) for v in box[:4]]
    return [x, y, x + w, y + h]


def bbox_iou_xywh(box_a, box_b):
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(box_a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(box_b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def load_gt(path):
    with Path(path).open("r") as f:
        gt = json.load(f)
    if isinstance(gt, list) and len(gt) == 1 and isinstance(gt[0], dict):
        gt = gt[0]
    if not isinstance(gt, dict) or "images" not in gt or "annotations" not in gt:
        raise ValueError("GT must be a COCO dict with images, annotations, and categories.")

    cat_to_obj = {}
    obj_ids = set()
    for cat in gt.get("categories", []):
        try:
            obj_id = int(cat["name"])
        except (KeyError, TypeError, ValueError):
            obj_id = int(cat["id"])
        cat_to_obj[int(cat["id"])] = obj_id
        obj_ids.add(obj_id)

    image_by_id = {int(img["id"]): img for img in gt["images"]}
    image_key_to_name = {frame_key(img["file_name"]): img["file_name"] for img in gt["images"]}

    gts = defaultdict(list)
    for ann in gt["annotations"]:
        if int(ann.get("iscrowd", 0)) != 0:
            continue
        img = image_by_id.get(int(ann["image_id"]))
        if img is None:
            continue
        obj_id = cat_to_obj[int(ann["category_id"])]
        box = [float(v) for v in ann["bbox"]]
        if box[2] <= 0.0 or box[3] <= 0.0:
            continue
        gts[frame_key(img["file_name"])].append(
            {
                "file_name": img["file_name"],
                "obj_id": obj_id,
                "bbox": box,
                "ann_id": int(ann.get("id", -1)),
            }
        )
    return gts, obj_ids, image_key_to_name


def load_predictions(path):
    with Path(path).open("r") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("Prediction file must be a dict: {file_name: detections}.")

    preds = defaultdict(list)
    for file_name, detections in raw.items():
        key = frame_key(file_name)
        for det_idx, det in enumerate(detections or []):
            if len(det) < 5:
                continue
            x, y, w, h = [float(v) for v in det[:4]]
            if w <= 0.0 or h <= 0.0:
                continue
            obj_id = int(det[4])
            score = float(det[5]) if len(det) >= 6 else 1.0
            if not math.isfinite(score):
                score = 1.0
            preds[key].append(
                {
                    "file_name": file_name,
                    "obj_id": obj_id,
                    "bbox": [x, y, w, h],
                    "score": score,
                    "det_idx": det_idx,
                }
            )
    return preds


def evaluate_at_iou(gts, preds, frame_keys, obj_ids, iou_thr):
    per_obj = {
        obj_id: {"tp": 0, "fp": 0, "fn": 0, "ious": [], "gt": 0, "pred": 0}
        for obj_id in sorted(obj_ids)
    }
    details = {"tp": [], "fp": [], "fn": []}

    for key in sorted(frame_keys, key=lambda value: (isinstance(value, str), value)):
        gt_frame = gts.get(key, [])
        pred_frame = preds.get(key, [])
        frame_obj_ids = set(obj_ids) | {item["obj_id"] for item in gt_frame} | {item["obj_id"] for item in pred_frame}

        for obj_id in sorted(frame_obj_ids):
            gt_items = [item for item in gt_frame if item["obj_id"] == obj_id]
            pred_items = [item for item in pred_frame if item["obj_id"] == obj_id]
            per_obj.setdefault(obj_id, {"tp": 0, "fp": 0, "fn": 0, "ious": [], "gt": 0, "pred": 0})
            per_obj[obj_id]["gt"] += len(gt_items)
            per_obj[obj_id]["pred"] += len(pred_items)

            pairs = []
            for pred_idx, pred in enumerate(pred_items):
                for gt_idx, gt in enumerate(gt_items):
                    iou = bbox_iou_xywh(pred["bbox"], gt["bbox"])
                    if iou >= iou_thr:
                        pairs.append((iou, pred_idx, gt_idx))
            pairs.sort(reverse=True)

            matched_preds = set()
            matched_gts = set()
            for iou, pred_idx, gt_idx in pairs:
                if pred_idx in matched_preds or gt_idx in matched_gts:
                    continue
                matched_preds.add(pred_idx)
                matched_gts.add(gt_idx)
                per_obj[obj_id]["tp"] += 1
                per_obj[obj_id]["ious"].append(iou)
                details["tp"].append(
                    {
                        "frame": pred_items[pred_idx]["file_name"],
                        "obj_id": obj_id,
                        "iou": iou,
                        "pred_bbox": pred_items[pred_idx]["bbox"],
                        "gt_bbox": gt_items[gt_idx]["bbox"],
                    }
                )

            for pred_idx, pred in enumerate(pred_items):
                if pred_idx not in matched_preds:
                    per_obj[obj_id]["fp"] += 1
                    best_iou = max((bbox_iou_xywh(pred["bbox"], gt["bbox"]) for gt in gt_items), default=0.0)
                    details["fp"].append(
                        {
                            "frame": pred["file_name"],
                            "obj_id": obj_id,
                            "best_iou_same_class": best_iou,
                            "pred_bbox": pred["bbox"],
                        }
                    )

            for gt_idx, gt in enumerate(gt_items):
                if gt_idx not in matched_gts:
                    per_obj[obj_id]["fn"] += 1
                    details["fn"].append(
                        {
                            "frame": gt["file_name"],
                            "obj_id": obj_id,
                            "gt_bbox": gt["bbox"],
                        }
                    )

    return per_obj, details


def ap_for_class(gts, preds, frame_keys, obj_id, iou_thr):
    gt_by_frame = {
        key: [item for item in gts.get(key, []) if item["obj_id"] == obj_id]
        for key in frame_keys
    }
    n_gt = sum(len(items) for items in gt_by_frame.values())
    if n_gt == 0:
        return None

    pred_items = []
    for key in frame_keys:
        for pred in preds.get(key, []):
            if pred["obj_id"] == obj_id:
                pred_items.append((key, pred))
    pred_items.sort(key=lambda item: item[1]["score"], reverse=True)

    matched = {key: set() for key in frame_keys}
    tps = []
    fps = []
    for key, pred in pred_items:
        best_iou = 0.0
        best_gt_idx = None
        for gt_idx, gt in enumerate(gt_by_frame.get(key, [])):
            if gt_idx in matched[key]:
                continue
            iou = bbox_iou_xywh(pred["bbox"], gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx is not None and best_iou >= iou_thr:
            matched[key].add(best_gt_idx)
            tps.append(1.0)
            fps.append(0.0)
        else:
            tps.append(0.0)
            fps.append(1.0)

    if not pred_items:
        return 0.0

    cum_tp = []
    cum_fp = []
    tp_total = 0.0
    fp_total = 0.0
    for tp, fp in zip(tps, fps):
        tp_total += tp
        fp_total += fp
        cum_tp.append(tp_total)
        cum_fp.append(fp_total)

    recalls = [tp / n_gt for tp in cum_tp]
    precisions = [tp / max(tp + fp, 1e-12) for tp, fp in zip(cum_tp, cum_fp)]

    ap = 0.0
    for recall_thr in [i / 100.0 for i in range(101)]:
        precision = max((p for p, r in zip(precisions, recalls) if r >= recall_thr), default=0.0)
        ap += precision
    return ap / 101.0


def mean_ap(gts, preds, frame_keys, obj_ids, iou_thresholds):
    aps_by_thr = {}
    for thr in iou_thresholds:
        aps = []
        for obj_id in sorted(obj_ids):
            ap = ap_for_class(gts, preds, frame_keys, obj_id, thr)
            if ap is not None:
                aps.append(ap)
        aps_by_thr[thr] = sum(aps) / len(aps) if aps else 0.0
    return aps_by_thr


def print_alignment_diagnostics(gts, preds, frame_keys, limit=20):
    rows = []
    for key in frame_keys:
        for pred in preds.get(key, []):
            best = None
            for gt in gts.get(key, []):
                iou = bbox_iou_xywh(pred["bbox"], gt["bbox"])
                if best is None or iou > best["iou"]:
                    best = {
                        "iou": iou,
                        "gt_obj_id": gt["obj_id"],
                        "gt_bbox": gt["bbox"],
                    }
            rows.append(
                {
                    "frame": pred["file_name"],
                    "pred_obj_id": pred["obj_id"],
                    "pred_bbox": pred["bbox"],
                    "best": best,
                }
            )
    rows.sort(key=lambda row: row["best"]["iou"] if row["best"] else 0.0, reverse=True)

    print("\nAlignment diagnostics, best GT overlap ignoring class:")
    for row in rows[:limit]:
        best = row["best"]
        if best is None:
            print(f"{row['frame']} pred obj {row['pred_obj_id']}: no GT boxes in this frame")
            continue
        print(
            f"{row['frame']} pred obj {row['pred_obj_id']} -> "
            f"best GT obj {best['gt_obj_id']} IoU {best['iou']:.4f}"
        )


def print_metrics(per_obj, aps, iou_thr, num_frames):
    total = {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0}
    all_ious = []
    for stats in per_obj.values():
        for key in total:
            total[key] += stats[key]
        all_ious.extend(stats["ious"])

    precision = total["tp"] / max(total["tp"] + total["fp"], 1)
    recall = total["tp"] / max(total["tp"] + total["fn"], 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    mean_iou = sum(all_ious) / len(all_ious) if all_ious else 0.0

    print(f"Frames evaluated: {num_frames}")
    print(f"GT boxes: {total['gt']} | Pred boxes: {total['pred']}")
    print(f"IoU threshold: {iou_thr:.2f}")
    print(f"TP: {total['tp']} | FP: {total['fp']} | FN: {total['fn']}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"Mean IoU of matched boxes: {mean_iou:.4f}")
    print(f"mAP@50:    {aps.get(0.50, 0.0):.4f}")
    if aps:
        print(f"mAP@50:95: {sum(aps.values()) / len(aps):.4f}")

    print("\nPer object:")
    print("obj_id | gt | pred | tp | fp | fn | precision | recall | mean_iou")
    for obj_id in sorted(per_obj):
        stats = per_obj[obj_id]
        if stats["gt"] == 0 and stats["pred"] == 0:
            continue
        obj_precision = stats["tp"] / max(stats["tp"] + stats["fp"], 1)
        obj_recall = stats["tp"] / max(stats["tp"] + stats["fn"], 1)
        obj_iou = sum(stats["ious"]) / len(stats["ious"]) if stats["ious"] else 0.0
        print(
            f"{obj_id:>6} | {stats['gt']:>2} | {stats['pred']:>4} | {stats['tp']:>2} | "
            f"{stats['fp']:>2} | {stats['fn']:>2} | {obj_precision:>9.4f} | "
            f"{obj_recall:>6.4f} | {obj_iou:>8.4f}"
        )


def main():
    args = parse_args()
    gts, obj_ids, image_key_to_name = load_gt(args.gt)
    preds = load_predictions(args.pred)
    allowed_keys = set(image_key_to_name)
    if args.frame_count is not None:
        if args.frame_count <= 0:
            raise ValueError("--frame-count must be > 0")
        allowed_keys = {key for key in allowed_keys if isinstance(key, int) and 0 <= key < args.frame_count}

    pred_keys_in_gt = set(preds) & allowed_keys
    if args.all_gt_frames:
        frame_keys = set(gts) & allowed_keys
    else:
        frame_keys = pred_keys_in_gt

    missing_pred_frames = sorted(set(preds) - allowed_keys)
    if missing_pred_frames:
        preview = ", ".join(str(v) for v in missing_pred_frames[:10])
        print(f"Warning: {len(missing_pred_frames)} prediction frames are not in GT and will be ignored: {preview}")
    if not args.all_gt_frames:
        ignored_gt = len((set(gts) & allowed_keys) - frame_keys)
        print(f"Evaluating only prediction frames. Ignored GT-only frames: {ignored_gt}")

    per_obj, details = evaluate_at_iou(gts, preds, frame_keys, obj_ids, args.iou)
    thresholds = [round(0.50 + i * 0.05, 2) for i in range(10)]
    aps = mean_ap(gts, preds, frame_keys, obj_ids, thresholds)
    print_metrics(per_obj, aps, args.iou, len(frame_keys))
    if args.diagnose:
        print_alignment_diagnostics(gts, preds, frame_keys)

    if args.output_matches:
        with Path(args.output_matches).open("w") as f:
            json.dump(details, f, indent=2)
        print(f"\nSaved match details to: {args.output_matches}")


if __name__ == "__main__":
    main()
