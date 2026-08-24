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

IMAGE_DIR = os.path.join(ROOT_DIR, "my_test_scene/rgb")
TEST_IMAGE_NAME = "labtest2.png"

OUTPUT_DETECTIONS_JSON = os.path.join(ROOT_DIR, "my_test_scene/detections_yolox2.json")
OUTPUT_VIS_DIR = os.path.join(ROOT_DIR, "output/yolox_detections_vis")
os.makedirs(OUTPUT_VIS_DIR, exist_ok=True)

CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45
MIN_BOX_SIZE = 20
# ======================================================


def run_yolox_detector():
    if not os.path.exists(YOLOX_CONFIG_FILE):
        print(f"Error: YOLOX config file not found at {YOLOX_CONFIG_FILE}")
        sys.exit(1)
    if not os.path.exists(YOLOX_WEIGHTS_FILE):
        print(f"Error: YOLOX weights file not found at {YOLOX_WEIGHTS_FILE}")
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

    image_path = os.path.join(IMAGE_DIR, TEST_IMAGE_NAME)
    if not os.path.exists(image_path):
        print(f"Error: Test image not found at {image_path}")
        sys.exit(1)

    print(f"Processing image: {TEST_IMAGE_NAME}")
    origin_img = cv2.imread(image_path)
    if origin_img is None:
        print(f"Error: Could not read image {image_path}")
        sys.exit(1)

    print("Running YOLOX inference...")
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
                detected_bboxes.append([float(x1), float(y1), float(w), float(h), cls_id + 1])

    print(f"Found {len(detected_bboxes)} detections.")

    final_detections_json = {TEST_IMAGE_NAME: detected_bboxes}
    with open(OUTPUT_DETECTIONS_JSON, "w") as f:
        json.dump(final_detections_json, f, indent=2)
    print(f"Detections saved to {OUTPUT_DETECTIONS_JSON}")

    vis_img = origin_img.copy()
    for det in detected_bboxes:
        x, y, w, h, obj_id = det
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis_img, f"Obj:{int(obj_id)}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    vis_output_path = os.path.join(OUTPUT_VIS_DIR, f"yolox_det4_{TEST_IMAGE_NAME}")
    cv2.imwrite(vis_output_path, vis_img)
    print(f"Visualized detections saved to {vis_output_path} with shape: {vis_img.shape}")


if __name__ == "__main__":
    run_yolox_detector()
