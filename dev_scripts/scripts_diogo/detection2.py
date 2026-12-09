import os
import sys
import torch
import cv2
import json

# Add 'core' to python path so imports work
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "core"))

try:
    from gdrn_modeling.demo.predictor_yolo import YoloPredictor
except ImportError as e:
    print(f"Error importing YOLOX specific modules: {e}")
    sys.exit(1)

# ================= USER CONFIGURATION =================
YOLOX_CONFIG_FILE = os.path.join(
    ROOT_DIR,
    "configs/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_pbr_ycbv_bop_test.py",
)
YOLOX_WEIGHTS_FILE = os.path.join(
    ROOT_DIR,
    "output/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_pbr_ycbv_bop_test/model_final.pth",
)

IMAGE_DIR = os.path.join(ROOT_DIR, "my_test_scene/testset")

OUTPUT_DETECTIONS_JSON = os.path.join(ROOT_DIR, "my_test_scene/detections_testset2.json")
OUTPUT_SCORES_TXT = os.path.join(ROOT_DIR, "my_test_scene/detections_testset_scores2.txt")
OUTPUT_VIS_DIR = os.path.join(ROOT_DIR, "output/yolox_detections_testset2")
os.makedirs(OUTPUT_VIS_DIR, exist_ok=True)

CONF_THRESHOLD = 0.6
NMS_THRESHOLD = 0.45
MIN_BOX_SIZE = 20
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
# ======================================================


def infer_single_image(predictor, image_name, origin_img):
    outputs = predictor.inference(origin_img)

    img_h, img_w = origin_img.shape[:2]
    test_h, test_w = predictor.cfg.test_size
    resize_ratio = min(test_h / img_h, test_w / img_w)

    # Needed for older predictor code paths that may still return boxes in resized coordinates.
    needs_rescale = False
    if outputs is not None and len(outputs) > 0 and outputs[0] is not None and outputs[0].numel() > 0:
        det_xyxy = outputs[0][:, 0:4].detach().cpu()
        max_x = float(torch.max(det_xyxy[:, [0, 2]]))
        max_y = float(torch.max(det_xyxy[:, [1, 3]]))
        if resize_ratio != 1.0 and max_x <= (test_w + 5) and max_y <= (test_h + 5):
            needs_rescale = True

    detected_bboxes = []
    vis_detections = []
    if outputs is not None and len(outputs) > 0 and outputs[0] is not None:
        for det_tensor in outputs[0]:
            x1, y1, x2, y2 = det_tensor[0:4].detach().cpu().numpy()

            if needs_rescale:
                x1 /= resize_ratio
                y1 /= resize_ratio
                x2 /= resize_ratio
                y2 /= resize_ratio

            score = det_tensor[4].detach().cpu().item() * det_tensor[5].detach().cpu().item()
            cls_id = int(det_tensor[6].detach().cpu().item())

            if score >= CONF_THRESHOLD:
                # sanitize coordinates to image bounds and remove invalid / tiny boxes
                x1 = max(0.0, min(float(x1), float(img_w - 1)))
                y1 = max(0.0, min(float(y1), float(img_h - 1)))
                x2 = max(0.0, min(float(x2), float(img_w - 1)))
                y2 = max(0.0, min(float(y2), float(img_h - 1)))
                w = x2 - x1
                h = y2 - y1
                if w < MIN_BOX_SIZE or h < MIN_BOX_SIZE:
                    continue
                obj_id = cls_id + 1
                detected_bboxes.append([float(x1), float(y1), float(w), float(h), obj_id])
                vis_detections.append([float(x1), float(y1), float(w), float(h), obj_id, float(score)])

    vis_img = origin_img.copy()
    for det in vis_detections:
        x, y, w, h, obj_id, score = det
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"Obj:{int(obj_id)} conf:{score:.3f}"
        cv2.putText(vis_img, label, (x1, max(15, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    vis_output_path = os.path.join(OUTPUT_VIS_DIR, f"yolox_det4_{image_name}")
    cv2.imwrite(vis_output_path, vis_img)
    print(f"{image_name}: {len(detected_bboxes)} detections | saved {vis_output_path}")

    return detected_bboxes, vis_detections


def run_yolox_detector():
    if not os.path.exists(YOLOX_CONFIG_FILE):
        print(f"Error: YOLOX config file not found at {YOLOX_CONFIG_FILE}")
        sys.exit(1)
    if not os.path.exists(YOLOX_WEIGHTS_FILE):
        print(f"Error: YOLOX weights file not found at {YOLOX_WEIGHTS_FILE}")
        sys.exit(1)
    if not os.path.isdir(IMAGE_DIR):
        print(f"Error: Image directory not found at {IMAGE_DIR}")
        sys.exit(1)

    image_names = sorted(
        [f for f in os.listdir(IMAGE_DIR) if os.path.isfile(os.path.join(IMAGE_DIR, f)) and f.lower().endswith(VALID_EXTS)]
    )
    if not image_names:
        print(f"Error: no images found in {IMAGE_DIR} with extensions {VALID_EXTS}")
        sys.exit(1)

    print(f"Loading YOLOX model from {YOLOX_WEIGHTS_FILE} using config {YOLOX_CONFIG_FILE}")
    predictor = YoloPredictor(
        exp_name="yolox-x",
        config_file_path=YOLOX_CONFIG_FILE,
        ckpt_file_path=YOLOX_WEIGHTS_FILE,
        fuse=False,
        fp16=False,
    )

    predictor.cfg.conf_thr = CONF_THRESHOLD
    predictor.cfg.nms_thr = NMS_THRESHOLD

    all_detections = {}
    score_lines = []
    for image_name in image_names:
        image_path = os.path.join(IMAGE_DIR, image_name)
        origin_img = cv2.imread(image_path)
        if origin_img is None:
            print(f"Warning: Could not read image {image_path}; skipping")
            continue
        detected_bboxes, vis_detections = infer_single_image(predictor, image_name, origin_img)
        all_detections[image_name] = detected_bboxes
        for det_idx, det in enumerate(vis_detections):
            x, y, w, h, obj_id, score = det
            score_lines.append(
                f"{image_name} det#{det_idx:02d} obj_id={int(obj_id)} score={score:.6f} bbox_xywh=[{x:.2f}, {y:.2f}, {w:.2f}, {h:.2f}]"
            )

    with open(OUTPUT_DETECTIONS_JSON, "w") as f:
        json.dump(all_detections, f, indent=2)
    print(f"Detections saved to {OUTPUT_DETECTIONS_JSON}")

    with open(OUTPUT_SCORES_TXT, "w") as f:
        f.write("\n".join(score_lines) + ("\n" if score_lines else ""))
    print(f"Detection scores saved to {OUTPUT_SCORES_TXT}")


if __name__ == "__main__":
    run_yolox_detector()
