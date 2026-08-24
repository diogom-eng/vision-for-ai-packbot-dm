import json
import re
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GT_JSON = "gt.json"                   # teu GT COCO exportado do CVAT
DET_TXT = "detections_testset_scores3.txt"          # teu txt do detector
PRED_JSON = "detections_testset3.json"


with open(GT_JSON, "r") as f:
    gt = json.load(f)

# Accept wrapped format: [ {images, annotations, categories, ...} ]
if isinstance(gt, list):
    if len(gt) == 1 and isinstance(gt[0], dict) and "images" in gt[0]:
        gt = gt[0]
    else:
        raise ValueError(
            f"GT_JSON is a list (len={len(gt)}), not a COCO dict. "
            "Please pass the full COCO annotations json."
        )

if not isinstance(gt, dict) or "images" not in gt or "categories" not in gt:
    raise ValueError(
        "Invalid COCO GT format: expected dict with keys "
        "['images', 'annotations', 'categories']"
    )

file_to_img_id = {im["file_name"]: im["id"] for im in gt["images"]}

# map obj_id (from txt, e.g. 14) -> category_id (from GT)
# because in your GT categories, `name` holds object label strings ("1","2","14","10"...)
obj_to_cat = {}
for c in gt["categories"]:
    try:
        obj_id = int(c["name"])
        obj_to_cat[obj_id] = c["id"]
    except Exception:
        pass

print("obj_to_cat mapping:", obj_to_cat)

# 2) Parse detection TXT lines
pat = re.compile(
    r'^(?P<file>\S+)\s+det#\d+\s+obj_id=(?P<obj>\d+)\s+score=(?P<score>[0-9]*\.?[0-9]+)\s+bbox_xywh=\[(?P<bbox>[^\]]+)\]$'
)

pred = []
num_skipped_img = 0
num_skipped_cls = 0

with open(DET_TXT, "r") as f:
    for ln in f:
        ln = ln.strip()
        if not ln:
            continue

        m = pat.match(ln)
        if not m:
            continue

        fn = m.group("file")
        obj_id = int(m.group("obj"))
        score = float(m.group("score"))
        x, y, w, h = [float(v.strip()) for v in m.group("bbox").split(",")]

        # keep only frames present in GT
        if fn not in file_to_img_id:
            num_skipped_img += 1
            continue

        # keep only classes present in GT categories
        if obj_id not in obj_to_cat:
            num_skipped_cls += 1
            continue

        # basic bbox validity
        if w <= 0 or h <= 0:
            continue

        pred.append({
            "image_id": file_to_img_id[fn],
            "category_id": obj_to_cat[obj_id],
            "bbox": [x, y, w, h],
            "score": score
        })

with open(PRED_JSON, "w") as f:
    json.dump(pred, f)

print(f"Saved {len(pred)} predictions to {PRED_JSON}")
print(f"Skipped (image not in GT): {num_skipped_img}")
print(f"Skipped (class not in GT): {num_skipped_cls}")

# 3) COCO evaluation
coco_gt = COCO(GT_JSON)
coco_dt = coco_gt.loadRes(PRED_JSON)

ev = COCOeval(coco_gt, coco_dt, "bbox")
ev.evaluate()
ev.accumulate()
ev.summarize()  # AP, AP50, AP75, APs, APm, APl, AR...