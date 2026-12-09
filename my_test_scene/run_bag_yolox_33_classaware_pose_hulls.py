"""Run 33-class YOLOX with official YCBV21 and class-aware custom GDRN models."""

import argparse
import json
import os
import os.path as osp
import sys
import time

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares

ROOT_DIR = osp.abspath(osp.join(osp.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.gdrn_modeling.demo.predictor_gdrn import GdrnPredictor
from core.gdrn_modeling.demo.predictor_yolo import YoloPredictor
from core.gdrn_modeling.engine.engine_utils import get_out_coor, get_out_mask
from core.gdrn_modeling.engine.gdrn_evaluator import get_img_model_points_with_coords2d
from video_inference import (
    build_mesh_vertex_cache,
    compute_bbox_iou,
    compute_points_bbox,
    compute_track_match_score,
    detection_to_candidate,
    draw_pose_hull,
    ensure_bag_has_frames,
    filter_pose_results,
    filter_yolo_outputs,
    get_display_tracks,
    initialize_track,
    project_pose_points,
    run_yolo_inference,
    start_realsense_live_pipeline,
    start_realsense_pipeline,
    update_tracks,
)

ORANGE_OBJ_ID = 22
ORANGE_CLS_ID = ORANGE_OBJ_ID - 1

CUSTOM_OBJS = {
    22: "orange",
    23: "toothbrush",
    24: "toothpaste",
    25: "egg_carton",
    26: "half_egg_carton",
    27: "apple",
    28: "lemon",
    29: "strawberry",
    30: "pear",
    31: "peach",
    32: "plum",
    33: "golf_ball",
}
CUSTOM_CONFIG_NAMES = {
    23: "102_toothbrush.py",
    24: "103_toothpaste.py",
    25: "100_egg_carton.py",
    26: "100_half_egg_carton.py",
    27: "027_apple.py",
    28: "028_lemon.py",
    29: "029_strawberry.py",
    30: "030_pear.py",
}
CUSTOM_OUTPUT_NAMES = {obj_id: config_name[:-3] for obj_id, config_name in CUSTOM_CONFIG_NAMES.items()}
FRUIT_OBJ_IDS = {27, 28, 29, 30, 31, 32, 33}

# Canonical object-frame calibration for the toothpaste model. The pear cannot
# use a fixed flip because its upright and lying estimates require different
# disambiguation and interact with the stable-support prior.
DEFAULT_LOCAL_Z_FLIP_OBJ_IDS = "24"

YCBV21_OBJS = {
    1: "master_chef_can",
    2: "cracker_box",
    3: "sugar_box",
    4: "tomato_soup_can",
    5: "mustard_bottle",
    6: "tuna_fish_can",
    7: "pudding_box",
    8: "gelatin_box",
    9: "potted_meat_can",
    10: "banana",
    11: "pitcher_base",
    12: "bleach_cleanser",
    13: "bowl",
    14: "mug",
    15: "power_drill",
    16: "wood_block",
    17: "scissors",
    18: "large_marker",
    19: "large_clamp",
    20: "extra_large_clamp",
    21: "foam_brick",
}


def parse_args():
    parser = argparse.ArgumentParser("Smoothed convex-hull pose visualization for the 33-class pipeline")
    parser.add_argument("--bag", default=osp.join(ROOT_DIR, "my_test_scene/rosbags/20260304_161322.bag"))
    parser.add_argument(
        "--live",
        action="store_true",
        help=(
            "Read from a connected RealSense camera instead of a bag. Frames produced "
            "while inference is busy are dropped by librealsense, keeping latency bounded."
        ),
    )
    parser.add_argument(
        "--yolo-config",
        default=osp.join(
            ROOT_DIR,
            "configs/yolox/bop_pbr/"
            "yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_orange_extra_fruit_33_pose_safe_50000_pbr_safe_bs32.py",
        ),
    )
    parser.add_argument(
        "--yolo-ckpt",
        default=osp.join(
            ROOT_DIR,
            "output/yolox/bop_pbr/"
            "yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_orange_extra_fruit_33_pose_safe_50000_pbr_safe_bs32/model_final.pth",
        ),
    )
    parser.add_argument(
        "--ycbv-gdrn-config",
        default=osp.join(
            ROOT_DIR,
            "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py",
        ),
    )
    parser.add_argument(
        "--ycbv-gdrn-ckpt",
        default=osp.join(
            ROOT_DIR,
            "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth",
        ),
    )
    parser.add_argument("--ycbv-models-dir", default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv/models"))
    parser.add_argument(
        "--orange-gdrn-config",
        default=osp.join(
            ROOT_DIR,
            "configs/gdrn/ycbvOrangePbrSO/"
            "convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_orange/017_orange_centered_pose_safe_50000.py",
        ),
    )
    parser.add_argument(
        "--orange-gdrn-ckpt",
        default=osp.join(
            ROOT_DIR,
            "output/gdrn/ycbvOrangePbrSO/"
            "convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_orange/017_orange_centered_pose_safe_50000/model_final.pth",
        ),
    )
    parser.add_argument("--orange-models-dir", default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv_orange_centered/models"))
    parser.add_argument("--extra-models-dir", default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv_extra_objects/models"))
    parser.add_argument("--fruit-models-dir", default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv_fruit_objects/models"))
    parser.add_argument(
        "--custom-gdrn-config",
        default=osp.join(
            ROOT_DIR,
            "configs/gdrn/ycbvNewPbr/"
            "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
            "new_objects_12_authors40e_inference.py",
        ),
    )
    parser.add_argument(
        "--custom-gdrn-ckpt",
        default=osp.join(
            ROOT_DIR,
            "output/gdrn/ycbvNewPbr/"
            "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
            "new_objects_12_authors40e/model_final.pth",
        ),
    )
    parser.add_argument(
        "--extra-config-root",
        default=osp.join(ROOT_DIR, "configs/gdrn/ycbvExtraPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_extra"),
    )
    parser.add_argument(
        "--fruit-config-root",
        default=osp.join(ROOT_DIR, "configs/gdrn/ycbvFruitPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_fruit"),
    )
    parser.add_argument(
        "--extra-output-root",
        default=osp.join(ROOT_DIR, "output/gdrn/ycbvExtraPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_extra"),
    )
    parser.add_argument(
        "--fruit-output-root",
        default=osp.join(ROOT_DIR, "output/gdrn/ycbvFruitPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_fruit"),
    )
    parser.add_argument(
        "--extra-train-root",
        default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv_orange_extra_26_lod_50000/train_pbr"),
        help="Rendered train_pbr root used to estimate generic bbox priors for the extra objects.",
    )
    parser.add_argument(
        "--fruit-train-root",
        default=osp.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv_orange_extra_fruit_30_pose_safe_50000/train_pbr"),
        help="Rendered train_pbr root used to estimate generic bbox priors for fruit objects.",
    )
    parser.add_argument(
        "--custom-train-root",
        default=osp.join(
            ROOT_DIR,
            "datasets/BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr",
        ),
        help="Optional rendered dataset used only to estimate bbox priors; inference works without it.",
    )
    parser.add_argument("--extra-use-pnp", action="store_true", help="Use PnP for the class-aware custom model (IDs 22-33).")
    parser.add_argument(
        "--custom-pnp-obj-ids",
        default=None,
        help="Optional comma-separated custom IDs that use PnP; the remaining custom IDs use direct GDRN pose.",
    )
    parser.add_argument(
        "--local-pnp-refine-obj-ids",
        default=None,
        help="Direct-pose object IDs refined locally from GDRN XYZ correspondences.",
    )
    parser.add_argument("--local-pnp-refine-max-angle-deg", type=float, default=12.0)
    parser.add_argument("--local-pnp-refine-min-improvement", type=float, default=0.02)
    parser.add_argument("--local-pnp-refine-max-points", type=int, default=400)
    parser.add_argument(
        "--pnp-fallback-to-direct",
        action="store_true",
        help=(
            "For selectively PnP-processed custom objects, preserve the direct GDRN "
            "pose whenever its projected geometry is more consistent with the detection."
        ),
    )
    parser.add_argument(
        "--pnp-direct-fallback-obj-ids",
        default=None,
        help=(
            "Optional comma-separated object IDs eligible for PnP-to-direct fallback. "
            "By default every --custom-pnp-obj-ids object is eligible."
        ),
    )
    parser.add_argument(
        "--stable-support-obj-ids",
        default=None,
        help=(
            "Optional comma-separated custom IDs whose rotation is ranked against "
            "mesh-derived stable poses when the object is resting on the observed table. "
            "Intended for asymmetric tabletop objects such as the half egg carton and pear."
        ),
    )
    parser.add_argument(
        "--stable-support-max-center-height",
        type=float,
        default=0.22,
        help="Maximum object-center height above the depth-estimated table plane in metres.",
    )
    parser.add_argument(
        "--stable-support-max-translation-shift",
        type=float,
        default=0.07,
        help="Maximum translation correction allowed while placing a stable pose on the table.",
    )
    parser.add_argument(
        "--stable-support-max-quality-drop",
        type=float,
        default=0.12,
        help="Maximum projected detection-consistency drop accepted for a stable pose.",
    )
    parser.add_argument(
        "--stable-support-temporal-weight",
        type=float,
        default=0.45,
        help="Penalty applied to stable-pose rotation changes relative to the matched track.",
    )
    parser.add_argument(
        "--stable-support-max-rotation-jump-deg",
        type=float,
        default=35.0,
        help="Maximum unconfirmed stable-pose rotation jump relative to a mature track.",
    )
    parser.add_argument(
        "--stable-support-temporal-weight-overrides",
        default=None,
        help="Per-object stable-pose temporal weights, for example '26:1.2'.",
    )
    parser.add_argument(
        "--stable-support-max-rotation-jump-overrides",
        default=None,
        help="Per-object stable-pose jump limits in degrees, for example '26:12'.",
    )
    parser.add_argument(
        "--disable-pear-lying-direction-correction",
        action="store_true",
        help=(
            "Disable table-plane-aware pear direction correction for lying poses "
            "and vertically inverted poses."
        ),
    )
    parser.add_argument(
        "--pear-lying-max-upright-cos",
        type=float,
        default=0.55,
        help=(
            "Maximum absolute cosine between the pear's semantic +Y axis and "
            "the table normal for the pose to be considered lying."
        ),
    )
    parser.add_argument("--extra-obj-ids", default="22,23,24,25,26,27,28,29,30,31,32,33")
    parser.add_argument(
        "--custom-model-obj-ids",
        default="22,23,24,25,26,27,28,29,30,31,32,33",
        help=(
            "Comma-separated object IDs in the exact class order used to train the "
            "class-aware custom GDRN checkpoint."
        ),
    )
    parser.add_argument("--new-objects-only", action="store_true", help="Skip the official YCBV21 pose model to reduce VRAM usage.")
    parser.add_argument(
        "--raw-model-output",
        action="store_true",
        help=(
            "Draw every valid instantaneous pose returned for YOLO detections above the confidence threshold. "
            "Disables pose consistency filters, tracking, temporal hold, EMA/SLERP smoothing, bbox priors, "
            "minimum box size, and per-class detection limits."
        ),
    )
    parser.add_argument(
        "--depth-refine",
        default="off",
        choices=("off", "fast", "sensor"),
        help=(
            "Pose depth refinement mode. 'fast' uses the existing GDRNPP rendered-vs-observed "
            "refinement. 'sensor' estimates a generic RGB-D translation from the detector box "
            "and mesh geometry. Both require aligned depth."
        ),
    )
    parser.add_argument(
        "--depth-refine-iterations",
        type=int,
        default=2,
        help="Number of rendered-vs-observed depth translation refinement iterations.",
    )
    parser.add_argument(
        "--sensor-depth-obj-ids",
        default=None,
        help=(
            "Optional comma-separated object IDs whose translation may be corrected by "
            "--depth-refine sensor. By default all inferred objects are eligible."
        ),
    )
    parser.add_argument(
        "--save-results-json",
        default=None,
        help="Optional JSON output containing every instantaneous pose and aggregate diagnostics.",
    )
    parser.add_argument("--save-video", default=osp.join(ROOT_DIR, "output/full_pipeline_33objects_classaware_smoothed_hulls.mp4"))
    parser.add_argument(
        "--no-save-video",
        action="store_true",
        help="Disable video encoding, which is recommended for minimum live latency.",
    )
    parser.add_argument(
        "--show-performance",
        action="store_true",
        help="Overlay rolling neural inference time and FPS on the output.",
    )
    parser.add_argument("--save-frames-dir", default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Skip this many aligned color frames before processing.",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames; 0 processes the full bag.")
    parser.add_argument(
        "--max-frame-timeouts",
        type=int,
        default=10,
        help="Stop only after this many consecutive RealSense frame timeouts.",
    )
    parser.add_argument("--det-score-thr", type=float, default=0.65)
    parser.add_argument(
        "--det-score-overrides",
        default=None,
        help=(
            "Per-object detector entry thresholds, for example '24:0.20'. "
            "This keeps weak classes without lowering the threshold for all 33 classes."
        ),
    )
    parser.add_argument(
        "--det-track-score-thr",
        type=float,
        default=None,
        help=(
            "Lower detector threshold used only to update an existing track. "
            "New tracks still require --det-score-thr. Defaults to the entry threshold."
        ),
    )
    parser.add_argument(
        "--det-track-score-overrides",
        default=None,
        help="Per-object continuation thresholds, for example '24:0.12'.",
    )
    parser.add_argument("--det-nms-thr", type=float, default=0.45)
    parser.add_argument("--min-box-size", type=float, default=10.0)
    parser.add_argument("--max-dets-per-class", type=int, default=1)
    parser.add_argument(
        "--max-dets-per-object-overrides",
        default=None,
        help=(
            "Optional post-hysteresis detection limits by BOP object ID, for "
            "example '23:1,24:1,25:1,26:1'. Objects not listed keep the "
            "--max-dets-per-class limit."
        ),
    )
    parser.add_argument("--det-class-agnostic-nms", action="store_true")
    parser.add_argument("--det-keep-single-instance", action="store_true")
    parser.add_argument(
        "--class-hysteresis-groups",
        default=None,
        help=(
            "Optional semicolon-separated groups of detector object IDs whose labels may "
            "temporarily be confused, for example '22,27;31,32'. A spatially matched, "
            "confirmed track keeps its previous class until the new class is observed for "
            "--class-switch-confirm-frames consecutive updates."
        ),
    )
    parser.add_argument(
        "--class-switch-confirm-frames",
        type=int,
        default=3,
        help="Consecutive spatial matches required before changing a tracked object's class.",
    )
    parser.add_argument(
        "--class-lock-min-hits",
        type=int,
        default=0,
        help=(
            "Permanently preserve the class of a spatially matched track after this many "
            "updates. Zero disables class locking. The track may still expire normally."
        ),
    )
    parser.add_argument(
        "--class-hysteresis-min-iou",
        type=float,
        default=0.30,
        help="Minimum bbox IoU for cross-class identity hysteresis.",
    )
    parser.add_argument(
        "--class-hysteresis-max-center-dist",
        type=float,
        default=0.20,
        help="Maximum normalized center distance for cross-class identity hysteresis.",
    )
    parser.add_argument(
        "--class-hysteresis-duplicate-iou",
        type=float,
        default=0.70,
        help=(
            "Suppress overlapping detections with different labels from the same confusion "
            "group when their IoU exceeds this value."
        ),
    )
    parser.add_argument(
        "--orange-apple-color-rescue",
        action="store_true",
        help=(
            "Relabel apple detections as orange when the detected crop has a "
            "strong orange HSV signature. Applied before class hysteresis."
        ),
    )
    parser.add_argument("--orange-color-min-fraction", type=float, default=0.55)
    parser.add_argument("--orange-color-max-green-fraction", type=float, default=0.15)
    parser.add_argument("--ycbv-use-pnp", action="store_true", help="Use PnP from predicted XYZ for the original 21 YCBV objects.")
    parser.add_argument(
        "--ycbv-pnp-fallback-to-direct",
        action="store_true",
        help=(
            "Keep PnP as the primary YCBV pose, but fall back to direct GDRN "
            "when only the direct pose satisfies the tabletop support test."
        ),
    )
    parser.add_argument(
        "--ycbv-table-support-obj-ids",
        default=None,
        help="Comma-separated YCBV IDs whose poses must be compatible with the estimated table plane.",
    )
    parser.add_argument(
        "--ycbv-table-support-max-gap",
        type=float,
        default=0.05,
        help="Maximum allowed gap in metres between the mesh bottom and the table plane.",
    )
    parser.add_argument(
        "--ycbv-table-support-max-penetration",
        type=float,
        default=0.04,
        help="Maximum allowed mesh penetration in metres below the table plane.",
    )
    parser.add_argument(
        "--ycbv-table-support-max-center-height",
        type=float,
        default=0.30,
        help="Maximum allowed object-centre height in metres above the table plane.",
    )
    parser.add_argument("--orange-use-pnp", action="store_true")
    parser.add_argument("--keep-bad-orange-pose", action="store_true", help="Draw orange pose even if it fails the pose-vs-detection filters.")
    parser.add_argument("--hull-thickness", type=int, default=4)
    parser.add_argument(
        "--draw-pose-axes",
        action="store_true",
        help="Draw object-frame X/Y/Z axes in red/green/blue over every displayed pose hull.",
    )
    parser.add_argument(
        "--pose-axis-length-scale",
        type=float,
        default=0.45,
        help="Axis length as a fraction of the largest mesh extent.",
    )
    parser.add_argument("--pose-axis-thickness", type=int, default=3)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument(
        "--table-roi",
        default=None,
        help="Table ROI as x1,y1,x2,y2 in pixel coordinates. By default YOLO runs on the full frame and detections outside this box are ignored.",
    )
    parser.add_argument(
        "--table-roi-norm",
        default=None,
        help="Inference ROI as normalized x1,y1,x2,y2 in [0,1], relative to the full frame.",
    )
    parser.add_argument(
        "--packbot-table-roi",
        action="store_true",
        help="Use the hardcoded table ROI for the packbot tabletop bags to suppress floor/robot false positives.",
    )
    parser.add_argument(
        "--packbot-185742-table-roi",
        action="store_true",
        help="Use the table ROI measured from packbot bag 20260619_185742.",
    )
    parser.add_argument(
        "--table-roi-mode",
        default="filter",
        choices=("filter", "crop"),
        help="filter keeps full-frame YOLO detections whose centers are inside the ROI; crop runs YOLO only on the ROI crop.",
    )

    parser.add_argument("--max-pose-box-growth", type=float, default=0.30)
    parser.add_argument("--max-pose-center-offset", type=float, default=0.25)
    parser.add_argument("--min-pose-bbox-iou", type=float, default=0.10)
    parser.add_argument(
        "--extra-max-pose-box-growth",
        type=float,
        default=None,
        help="Optional pose-vs-detection growth threshold override for extra objects only.",
    )
    parser.add_argument(
        "--extra-max-pose-center-offset",
        type=float,
        default=None,
        help="Optional pose-vs-detection center-offset override for extra objects only.",
    )
    parser.add_argument(
        "--extra-min-pose-bbox-iou",
        type=float,
        default=None,
        help="Optional pose-vs-detection IoU threshold override for extra objects only.",
    )
    parser.add_argument(
        "--pose-growth-overrides",
        default=None,
        help="Per-object max growth values, for example '23:1.0,24:4.2'.",
    )
    parser.add_argument(
        "--keep-bad-extra-pose",
        action="store_true",
        help="Draw extra-object poses even if they fail the pose-vs-detection filters; useful for debugging weak single-object pose models.",
    )
    parser.add_argument("--extra-max-input-dets", type=int, default=5)
    parser.add_argument("--extra-prior-weight", type=float, default=0.35)
    parser.add_argument("--extra-track-score-weight", type=float, default=0.75)
    parser.add_argument("--disable-extra-priors", action="store_true")
    parser.add_argument("--track-min-iou", type=float, default=0.10)
    parser.add_argument("--track-max-center-dist", type=float, default=0.35)
    parser.add_argument("--track-max-missed", type=int, default=3)
    parser.add_argument("--track-min-hits", type=int, default=2)
    parser.add_argument("--track-hold-frames", type=int, default=2)
    parser.add_argument(
        "--track-hold-overrides",
        default=None,
        help="Per-object display hold frames, for example '23:8'.",
    )
    parser.add_argument(
        "--detection-pose-hold-obj-ids",
        default=None,
        help=(
            "Reuse the last accepted rotation for these object IDs while a matching "
            "detection remains visible, updating translation from sensor depth."
        ),
    )
    parser.add_argument(
        "--translation-ema-overrides",
        default=None,
        help="Per-object translation EMA alpha values, for example '26:0.12'.",
    )
    parser.add_argument(
        "--rotation-slerp-overrides",
        default=None,
        help="Per-object rotation SLERP alpha values, for example '26:0.08'.",
    )
    parser.add_argument(
        "--local-z-flip-obj-ids",
        default=DEFAULT_LOCAL_Z_FLIP_OBJ_IDS,
        help=(
            "Apply a fixed 180-degree local-Z canonical-frame correction to these "
            f"pose object IDs (default: {DEFAULT_LOCAL_Z_FLIP_OBJ_IDS}). Pass an "
            "empty value to disable it for raw-model evaluation."
        ),
    )
    parser.add_argument(
        "--mesh-x-scale-overrides",
        default=None,
        help="Per-object X-axis mesh scale used for projection and display, for example '23:1.10'.",
    )
    parser.add_argument(
        "--mesh-scale-overrides",
        default=None,
        help=(
            "Per-object isotropic mesh projection/display scale, for example '32:1.14'. "
            "Use only after measuring a persistent hull-to-detection size bias."
        ),
    )
    parser.add_argument(
        "--strict-table-tracking",
        action="store_true",
        help="Use stricter track-confirmation defaults to suppress short false-positive bursts on tabletop videos.",
    )
    parser.add_argument("--translation-ema-alpha", type=float, default=0.35)
    parser.add_argument("--rotation-slerp-alpha", type=float, default=0.35)
    parser.add_argument(
        "--rotation-gate-obj-ids",
        default=None,
        help="Comma-separated IDs whose large frame-to-frame rotation jumps require confirmation.",
    )
    parser.add_argument("--rotation-gate-max-jump-deg", type=float, default=40.0)
    parser.add_argument("--rotation-gate-confirm-frames", type=int, default=3)
    parser.add_argument("--rotation-gate-confirm-angle-deg", type=float, default=18.0)
    parser.add_argument(
        "--rotation-gate-max-jump-overrides",
        default=None,
        help="Per-object rotation jump limits in degrees, for example '26:22,28:25'.",
    )
    parser.add_argument(
        "--rotation-gate-confirm-frames-overrides",
        default=None,
        help="Per-object consecutive confirmations, for example '26:2,28:3'.",
    )
    parser.add_argument(
        "--rotation-gate-confirm-angle-overrides",
        default=None,
        help="Per-object confirmation tolerances in degrees, for example '26:12,28:15'.",
    )
    parser.add_argument("--static-translation-thr", type=float, default=0.005)
    parser.add_argument("--static-rotation-thr-deg", type=float, default=3.0)
    parser.add_argument("--mug-obj-id", type=int, default=14)
    parser.add_argument("--mug-symmetry-axis", default="y", choices=("x", "y", "z"))
    parser.add_argument("--mug-symmetry-samples", type=int, default=72)
    parser.add_argument("--mug-rotation-jump-thr-deg", type=float, default=35.0)
    parser.add_argument("--mug-translation-jump-thr", type=float, default=0.03)
    parser.add_argument("--mug-translation-ema-alpha", type=float, default=0.20)
    parser.add_argument("--mug-rotation-slerp-alpha", type=float, default=0.18)
    parser.add_argument("--mug-static-translation-thr", type=float, default=0.006)
    parser.add_argument("--mug-static-rotation-thr-deg", type=float, default=8.0)
    parser.add_argument("--mug-static-min-updates", type=int, default=5)
    parser.add_argument("--mug-static-freeze-max-jump-deg", type=float, default=12.0)
    parser.add_argument("--mug-rotation-confirmation-frames", type=int, default=3)
    parser.add_argument("--mug-confirmation-angle-thr-deg", type=float, default=10.0)
    parser.add_argument("--orange-obj-id", type=int, default=ORANGE_OBJ_ID)
    parser.add_argument("--orange-translation-ema-alpha", type=float, default=0.12)
    parser.add_argument("--orange-rotation-slerp-alpha", type=float, default=0.05)
    parser.add_argument(
        "--orange-freeze-rotation",
        action="store_true",
        help="Keep orange orientation stable after tracking starts; useful because the orange is visually near-symmetric.",
    )
    parser.add_argument(
        "--orange-pose-from-bbox",
        action="store_true",
        help="For the near-spherical orange, estimate translation from the detector bbox and mesh diameter for a more stable visual hull.",
    )
    return parser.parse_args()


def get_custom_paths(args, obj_id):
    if int(obj_id) in FRUIT_OBJ_IDS:
        return args.fruit_config_root, args.fruit_output_root, args.fruit_models_dir, args.fruit_train_root
    return args.extra_config_root, args.extra_output_root, args.extra_models_dir, args.extra_train_root


def get_custom_model_paths(args):
    paths = {}
    for obj_id in CUSTOM_OBJS:
        if obj_id == ORANGE_OBJ_ID:
            models_dir = args.orange_models_dir
        elif obj_id in FRUIT_OBJ_IDS:
            models_dir = args.fruit_models_dir
        else:
            models_dir = args.extra_models_dir
        paths[obj_id] = osp.join(models_dir, f"obj_{obj_id:06d}.ply")
    return paths


def _parse_roi_csv(raw_value):
    values = [float(v.strip()) for v in str(raw_value).split(",") if v.strip()]
    if len(values) != 4:
        raise ValueError(f"ROI must have 4 comma-separated values, got: {raw_value}")
    return values


def parse_obj_id_csv(raw_value):
    if raw_value is None:
        return set()
    return {
        int(value)
        for value in str(raw_value).split(",")
        if value.strip()
    }


def resolve_table_roi(args, image_w, image_h):
    roi = None
    if args.packbot_185742_table_roi:
        roi = [0.29, 0.36, 0.85, 0.89]
        is_norm = True
    elif args.packbot_table_roi:
        roi = [0.29, 0.21, 0.85, 0.92]
        is_norm = True
    elif args.table_roi_norm:
        roi = _parse_roi_csv(args.table_roi_norm)
        is_norm = True
    elif args.table_roi:
        roi = _parse_roi_csv(args.table_roi)
        is_norm = False
    else:
        return None

    if is_norm:
        x1 = int(round(roi[0] * image_w))
        y1 = int(round(roi[1] * image_h))
        x2 = int(round(roi[2] * image_w))
        y2 = int(round(roi[3] * image_h))
    else:
        x1, y1, x2, y2 = [int(round(v)) for v in roi]

    x1 = max(0, min(x1, image_w - 1))
    y1 = max(0, min(y1, image_h - 1))
    x2 = max(x1 + 1, min(x2, image_w))
    y2 = max(y1 + 1, min(y2, image_h))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid table ROI after clipping: {(x1, y1, x2, y2)}")
    return (x1, y1, x2, y2)


def crop_image_for_table_roi(image, roi_xyxy):
    if roi_xyxy is None:
        return image
    x1, y1, x2, y2 = roi_xyxy
    return image[y1:y2, x1:x2]


def remap_detections_from_roi(det_out, roi_xyxy):
    if roi_xyxy is None or det_out is None or not det_out or det_out[0] is None:
        return det_out
    x1, y1, _, _ = roi_xyxy
    remapped = []
    for dets in det_out:
        if dets is None:
            remapped.append(None)
            continue
        shifted = dets.detach().clone()
        shifted[:, [0, 2]] += float(x1)
        shifted[:, [1, 3]] += float(y1)
        remapped.append(shifted)
    return remapped


def filter_detections_by_roi(det_out, roi_xyxy):
    if roi_xyxy is None or det_out is None or not det_out:
        return det_out
    x1, y1, x2, y2 = [float(v) for v in roi_xyxy]
    filtered = []
    for dets in det_out:
        if dets is None:
            filtered.append(None)
            continue
        centers_x = 0.5 * (dets[:, 0] + dets[:, 2])
        centers_y = 0.5 * (dets[:, 1] + dets[:, 3])
        keep = (centers_x >= x1) & (centers_x <= x2) & (centers_y >= y1) & (centers_y <= y2)
        kept = dets[keep]
        filtered.append(kept if kept.numel() else None)
    return filtered


def apply_strict_table_tracking_defaults(args):
    if not args.strict_table_tracking:
        return
    args.track_min_hits = max(int(args.track_min_hits), 3)
    args.track_hold_frames = max(int(args.track_hold_frames), 2)
    args.track_max_missed = max(int(args.track_max_missed), int(args.track_hold_frames))
    args.max_dets_per_class = 1 if int(args.max_dets_per_class) <= 0 else min(int(args.max_dets_per_class), 1)
    args.det_keep_single_instance = True


def validate_paths(args):
    if args.det_track_score_thr is not None:
        if not 0.0 <= float(args.det_track_score_thr) <= float(args.det_score_thr):
            raise ValueError(
                "--det-track-score-thr must be between 0 and --det-score-thr"
            )
    if int(args.class_switch_confirm_frames) < 1:
        raise ValueError("--class-switch-confirm-frames must be >= 1")
    if int(args.class_lock_min_hits) < 0:
        raise ValueError("--class-lock-min-hits must be >= 0")
    if not 0.0 <= float(args.class_hysteresis_min_iou) <= 1.0:
        raise ValueError("--class-hysteresis-min-iou must be in [0, 1]")
    if float(args.class_hysteresis_max_center_dist) < 0.0:
        raise ValueError("--class-hysteresis-max-center-dist must be >= 0")
    if not 0.0 <= float(args.class_hysteresis_duplicate_iou) <= 1.0:
        raise ValueError("--class-hysteresis-duplicate-iou must be in [0, 1]")
    if float(args.stable_support_max_center_height) <= 0.0:
        raise ValueError("--stable-support-max-center-height must be > 0")
    if float(args.stable_support_max_translation_shift) <= 0.0:
        raise ValueError("--stable-support-max-translation-shift must be > 0")
    if float(args.stable_support_max_quality_drop) < 0.0:
        raise ValueError("--stable-support-max-quality-drop must be >= 0")
    if float(args.stable_support_temporal_weight) < 0.0:
        raise ValueError("--stable-support-temporal-weight must be >= 0")
    if float(args.stable_support_max_rotation_jump_deg) <= 0.0:
        raise ValueError("--stable-support-max-rotation-jump-deg must be > 0")
    if float(args.ycbv_table_support_max_gap) < 0.0:
        raise ValueError("--ycbv-table-support-max-gap must be >= 0")
    if float(args.ycbv_table_support_max_penetration) < 0.0:
        raise ValueError("--ycbv-table-support-max-penetration must be >= 0")
    if float(args.ycbv_table_support_max_center_height) <= 0.0:
        raise ValueError("--ycbv-table-support-max-center-height must be > 0")
    if not 0.0 <= float(args.pear_lying_max_upright_cos) <= 1.0:
        raise ValueError("--pear-lying-max-upright-cos must be in [0, 1]")
    if float(args.rotation_gate_max_jump_deg) <= 0.0:
        raise ValueError("--rotation-gate-max-jump-deg must be > 0")
    if int(args.rotation_gate_confirm_frames) < 1:
        raise ValueError("--rotation-gate-confirm-frames must be >= 1")
    if float(args.rotation_gate_confirm_angle_deg) <= 0.0:
        raise ValueError("--rotation-gate-confirm-angle-deg must be > 0")
    if float(args.local_pnp_refine_max_angle_deg) <= 0.0:
        raise ValueError("--local-pnp-refine-max-angle-deg must be > 0")
    if not 0.0 <= float(args.local_pnp_refine_min_improvement) < 1.0:
        raise ValueError("--local-pnp-refine-min-improvement must be in [0, 1)")
    if int(args.local_pnp_refine_max_points) < 6:
        raise ValueError("--local-pnp-refine-max-points must be >= 6")
    required_names = [
        "yolo_config",
        "yolo_ckpt",
        "custom_gdrn_config",
        "custom_gdrn_ckpt",
        "orange_models_dir",
        "extra_models_dir",
        "fruit_models_dir",
    ]
    if not args.live:
        required_names.insert(0, "bag")
    if not args.new_objects_only:
        required_names.extend(("ycbv_gdrn_config", "ycbv_gdrn_ckpt", "ycbv_models_dir"))
    for name in required_names:
        path = getattr(args, name)
        if not osp.exists(path):
            raise FileNotFoundError(f"--{name.replace('_', '-')} not found: {path}")

    selected_extra_ids = [int(value) for value in args.extra_obj_ids.split(",") if value.strip()]
    custom_model_obj_ids = [
        int(value) for value in args.custom_model_obj_ids.split(",") if value.strip()
    ]
    if not custom_model_obj_ids:
        raise ValueError("--custom-model-obj-ids must contain at least one object ID")
    if len(custom_model_obj_ids) != len(set(custom_model_obj_ids)):
        raise ValueError("--custom-model-obj-ids must not contain duplicate IDs")
    unknown_model_ids = sorted(set(custom_model_obj_ids) - set(CUSTOM_OBJS))
    if unknown_model_ids:
        raise ValueError(f"Unknown --custom-model-obj-ids: {unknown_model_ids}")
    custom_pnp_obj_ids = set()
    if args.custom_pnp_obj_ids is not None:
        custom_pnp_obj_ids = {
            int(value)
            for value in args.custom_pnp_obj_ids.split(",")
            if value.strip()
        }
    unknown_ids = sorted(set(selected_extra_ids) - set(CUSTOM_OBJS))
    if unknown_ids:
        raise ValueError(f"Unknown --extra-obj-ids: {unknown_ids}")
    untrained_ids = sorted(set(selected_extra_ids) - set(custom_model_obj_ids))
    if untrained_ids:
        raise ValueError(
            f"--extra-obj-ids contains IDs absent from --custom-model-obj-ids: {untrained_ids}"
        )
    unknown_pnp_ids = sorted(custom_pnp_obj_ids - set(CUSTOM_OBJS))
    if unknown_pnp_ids:
        raise ValueError(f"Unknown --custom-pnp-obj-ids: {unknown_pnp_ids}")
    pnp_direct_fallback_obj_ids = parse_obj_id_csv(
        args.pnp_direct_fallback_obj_ids
    )
    invalid_fallback_ids = sorted(
        pnp_direct_fallback_obj_ids - custom_pnp_obj_ids
    )
    if invalid_fallback_ids:
        raise ValueError(
            "--pnp-direct-fallback-obj-ids must be a subset of "
            f"--custom-pnp-obj-ids: {invalid_fallback_ids}"
        )
    stable_support_obj_ids = parse_obj_id_csv(args.stable_support_obj_ids)
    ycbv_table_support_obj_ids = parse_obj_id_csv(
        args.ycbv_table_support_obj_ids
    )
    rotation_gate_obj_ids = parse_obj_id_csv(args.rotation_gate_obj_ids)
    local_pnp_refine_obj_ids = parse_obj_id_csv(args.local_pnp_refine_obj_ids)
    unknown_support_ids = sorted(stable_support_obj_ids - set(CUSTOM_OBJS))
    if unknown_support_ids:
        raise ValueError(
            f"Unknown --stable-support-obj-ids: {unknown_support_ids}"
        )
    unknown_ycbv_support_ids = sorted(
        ycbv_table_support_obj_ids - set(YCBV21_OBJS)
    )
    if unknown_ycbv_support_ids:
        raise ValueError(
            f"Unknown --ycbv-table-support-obj-ids: {unknown_ycbv_support_ids}"
        )
    known_obj_ids = set(YCBV21_OBJS) | set(CUSTOM_OBJS)
    unknown_rotation_gate_ids = sorted(rotation_gate_obj_ids - known_obj_ids)
    if unknown_rotation_gate_ids:
        raise ValueError(
            f"Unknown --rotation-gate-obj-ids: {unknown_rotation_gate_ids}"
        )
    unknown_local_refine_ids = sorted(local_pnp_refine_obj_ids - set(CUSTOM_OBJS))
    if unknown_local_refine_ids:
        raise ValueError(
            f"Unknown --local-pnp-refine-obj-ids: {unknown_local_refine_ids}"
        )
    overlapping_pnp_ids = sorted(local_pnp_refine_obj_ids & custom_pnp_obj_ids)
    if overlapping_pnp_ids:
        raise ValueError(
            "--local-pnp-refine-obj-ids must use direct GDRN pose, not full PnP: "
            f"{overlapping_pnp_ids}"
        )
    for group in parse_class_hysteresis_groups(args.class_hysteresis_groups):
        unknown_group_ids = sorted(group - known_obj_ids)
        if unknown_group_ids:
            raise ValueError(
                f"Unknown IDs in --class-hysteresis-groups: {unknown_group_ids}"
            )
    if args.sensor_depth_obj_ids is not None:
        sensor_depth_obj_ids = {
            int(value)
            for value in args.sensor_depth_obj_ids.split(",")
            if value.strip()
        }
        unknown_depth_ids = sorted(
            sensor_depth_obj_ids - (set(YCBV21_OBJS) | set(CUSTOM_OBJS))
        )
        if unknown_depth_ids:
            raise ValueError(f"Unknown --sensor-depth-obj-ids: {unknown_depth_ids}")
    model_paths = get_custom_model_paths(args)
    for obj_id, model_path in model_paths.items():
        if obj_id in selected_extra_ids and not osp.isfile(model_path):
            raise FileNotFoundError(f"Custom mesh not found for obj_id={obj_id}: {model_path}")


def empty_filter_stats():
    return {
        "num_pose_candidates": 0,
        "num_pose_kept": 0,
        "rejected_missing_mesh": 0,
        "rejected_invalid_projection": 0,
        "rejected_growth": 0,
        "rejected_center": 0,
        "rejected_iou": 0,
    }


def empty_tracking_metrics():
    metrics = {
        "created_tracks": 0,
        "dropped_tracks": 0,
        "matched_updates": 0,
        "mug_symmetry_corrections": 0,
        "mug_rotation_freezes": 0,
        "mug_rotation_unlocks": 0,
    }
    for prefix in ("all", "static", "motion"):
        metrics[f"{prefix}_count"] = 0
        metrics[f"{prefix}_raw_translation_jump_sum"] = 0.0
        metrics[f"{prefix}_smooth_translation_jump_sum"] = 0.0
        metrics[f"{prefix}_raw_rotation_jump_deg_sum"] = 0.0
        metrics[f"{prefix}_smooth_rotation_jump_deg_sum"] = 0.0
    return metrics


def add_stats(total, cur):
    for key, value in cur.items():
        total[key] += int(value)


def pose_result_record(frame_idx, family, res):
    record = {
        "frame_id": int(frame_idx),
        "family": str(family),
        "obj_id": int(res["obj_id"]),
        "score": float(res.get("score", 1.0)),
        "bbox_est": np.asarray(res["bbox_est"], dtype=np.float32).reshape(4).tolist(),
        "R": np.asarray(res["R"], dtype=np.float32).reshape(3, 3).tolist(),
        "t": np.asarray(res["t"], dtype=np.float32).reshape(3).tolist(),
    }
    if "depth_translation" in res:
        record["depth_translation"] = res["depth_translation"]
    if "local_pnp_refinement" in res:
        record["local_pnp_refinement"] = res["local_pnp_refinement"]
    if "pose_source" in res:
        record["pose_source"] = str(res["pose_source"])
    return record


def finite_distribution_summary(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return {
        "count": int(arr.size),
        "median": float(np.median(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def refine_pose_translations_from_sensor_depth(
    results,
    depth_raw,
    depth_scale_m,
    camera_K,
    mesh_vertices_cache,
    allowed_obj_ids=None,
):
    if depth_raw is None or depth_scale_m is None:
        return

    image_h, image_w = depth_raw.shape[:2]
    K_inv = np.linalg.inv(np.asarray(camera_K, dtype=np.float64))
    for res in results:
        obj_id = int(res["obj_id"])
        if allowed_obj_ids is not None and obj_id not in allowed_obj_ids:
            continue
        vertices = mesh_vertices_cache.get(obj_id)
        if vertices is None:
            continue

        bbox = np.asarray(res["bbox_est"], dtype=np.float64).reshape(4)
        x1 = max(0, min(int(np.floor(bbox[0])), image_w - 1))
        y1 = max(0, min(int(np.floor(bbox[1])), image_h - 1))
        x2 = max(x1 + 1, min(int(np.ceil(bbox[2])), image_w))
        y2 = max(y1 + 1, min(int(np.ceil(bbox[3])), image_h))
        inset_x = int(round(0.10 * (x2 - x1)))
        inset_y = int(round(0.10 * (y2 - y1)))
        ix1, iy1 = x1 + inset_x, y1 + inset_y
        ix2, iy2 = x2 - inset_x, y2 - inset_y
        if ix2 <= ix1 or iy2 <= iy1:
            ix1, iy1, ix2, iy2 = x1, y1, x2, y2

        depth_values = (
            depth_raw[iy1:iy2, ix1:ix2].astype(np.float64).reshape(-1)
            * float(depth_scale_m)
        )
        depth_values = depth_values[
            np.isfinite(depth_values)
            & (depth_values > 0.10)
            & (depth_values < 5.0)
        ]
        if depth_values.size < 20:
            continue

        foreground_limit = float(np.quantile(depth_values, 0.30))
        foreground_depth = depth_values[depth_values <= foreground_limit]
        if foreground_depth.size < 10:
            continue
        surface_z = float(np.median(foreground_depth))

        rotation = np.asarray(res["R"], dtype=np.float64).reshape(3, 3)
        rotated_z = (np.asarray(vertices, dtype=np.float64) @ rotation.T)[:, 2]
        front_offset = float(np.quantile(rotated_z, 0.02))
        center_z = surface_z - front_offset
        if not np.isfinite(center_z) or center_z <= 0.10:
            continue

        u = 0.5 * (bbox[0] + bbox[2])
        v = 0.5 * (bbox[1] + bbox[3])
        ray = K_inv @ np.array([u, v, 1.0], dtype=np.float64)
        ray /= ray[2]
        old_translation = np.asarray(res["t"], dtype=np.float64).reshape(3)
        new_translation = ray * center_z
        depth_info = {
            "method": "sensor_bbox",
            "valid_pixels": int(depth_values.size),
            "surface_z_m": surface_z,
            "center_z_m": center_z,
            "delta_m": float(np.linalg.norm(new_translation - old_translation)),
        }
        old_quality = pose_projection_quality(res, vertices, camera_K)
        candidate = dict(res)
        candidate["t"] = new_translation.astype(np.float32)
        new_quality = pose_projection_quality(candidate, vertices, camera_K)
        depth_info["projection_quality_before"] = float(old_quality)
        depth_info["projection_quality_after"] = float(new_quality)

        # Sensor depth is a translation cue, not permission to replace a pose
        # with a hypothesis that agrees less with its originating detection.
        if not np.isfinite(new_quality) or new_quality + 0.05 < old_quality:
            depth_info["accepted"] = False
            res["depth_translation"] = depth_info
            continue

        depth_info["accepted"] = True
        res["t"] = new_translation.astype(np.float32)
        res["depth_translation"] = depth_info


def _robust_log_stats(values):
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    median = float(np.median(arr))
    q25 = float(np.quantile(arr, 0.25))
    q75 = float(np.quantile(arr, 0.75))
    scale = max(q75 - q25, 0.15)
    return {"median": median, "scale": scale}


def load_extra_detection_priors(train_root, obj_ids, image_hw):
    priors = {}
    if not train_root or not osp.isdir(train_root):
        return priors

    obj_ids = [int(obj_id) for obj_id in obj_ids]
    image_h, image_w = int(image_hw[0]), int(image_hw[1])
    aspect_logs = {obj_id: [] for obj_id in obj_ids}
    area_logs = {obj_id: [] for obj_id in obj_ids}

    scene_dirs = sorted(
        scene_dir for scene_dir in os.listdir(train_root)
        if osp.isdir(osp.join(train_root, scene_dir))
    )
    for scene_dir in scene_dirs:
        scene_root = osp.join(train_root, scene_dir)
        gt_path = osp.join(scene_root, "scene_gt.json")
        info_path = osp.join(scene_root, "scene_gt_info.json")
        if not (osp.exists(gt_path) and osp.exists(info_path)):
            continue
        with open(gt_path, 'r') as f:
            gt_dict = json.load(f)
        with open(info_path, 'r') as f:
            info_dict = json.load(f)

        for im_id, gt_annos in gt_dict.items():
            info_annos = info_dict.get(im_id, [])
            for gt_anno, info_anno in zip(gt_annos, info_annos):
                obj_id = int(gt_anno.get("obj_id", -1))
                if obj_id not in aspect_logs:
                    continue
                bbox = info_anno.get("bbox_visib") or info_anno.get("bbox_obj")
                if bbox is None or len(bbox) != 4:
                    continue
                w = max(float(bbox[2]), 1.0)
                h = max(float(bbox[3]), 1.0)
                area_frac = max((w * h) / float(max(image_w * image_h, 1)), 1e-8)
                aspect_logs[obj_id].append(float(np.log(w / h)))
                area_logs[obj_id].append(float(np.log(area_frac)))

    for obj_id in obj_ids:
        aspect_stats = _robust_log_stats(aspect_logs[obj_id])
        area_stats = _robust_log_stats(area_logs[obj_id])
        if aspect_stats is None or area_stats is None:
            continue
        priors[obj_id] = {
            "log_aspect": aspect_stats,
            "log_area": area_stats,
            "count": len(aspect_logs[obj_id]),
        }
    return priors


def score_extra_detection_row(det_row, obj_id, tracks, priors, image_hw, args):
    x1, y1, x2, y2 = [float(v) for v in det_row[:4]]
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    score = float(det_row[4] * det_row[5])

    if priors and int(obj_id) in priors and not args.disable_extra_priors:
        image_h, image_w = int(image_hw[0]), int(image_hw[1])
        prior = priors[int(obj_id)]
        log_aspect = float(np.log(w / h))
        log_area = float(np.log(max((w * h) / float(max(image_w * image_h, 1)), 1e-8)))
        aspect_penalty = abs(log_aspect - prior["log_aspect"]["median"]) / prior["log_aspect"]["scale"]
        area_penalty = abs(log_area - prior["log_area"]["median"]) / prior["log_area"]["scale"]
        score -= float(args.extra_prior_weight) * (0.5 * aspect_penalty + 0.5 * area_penalty)

    candidate_stub = {"obj_id": int(obj_id), "bbox": np.asarray(det_row[:4], dtype=np.float32)}
    best_track_score = None
    for track in tracks:
        if int(track["obj_id"]) != int(obj_id):
            continue
        match_score = compute_track_match_score(
            track,
            candidate_stub,
            min_iou=float(args.track_min_iou),
            max_center_dist=float(args.track_max_center_dist),
        )
        if match_score is None:
            continue
        if best_track_score is None or match_score > best_track_score:
            best_track_score = match_score
    if best_track_score is not None:
        score += float(args.extra_track_score_weight) * float(best_track_score)

    return score


def filter_ycbv21_for_gdrn(det_out):
    if det_out is None or det_out[0] is None:
        return None
    dets = det_out[0].detach().clone()
    if dets.numel() == 0:
        return None
    keep = dets[:, 6].to(torch.long) < ORANGE_CLS_ID
    ycbv = dets[keep]
    if ycbv.numel() == 0:
        return None
    return [ycbv]


def filter_custom_classaware_for_gdrn(
    det_out, obj_ids, model_obj_ids, tracks, priors, image_hw, args
):
    """Select custom detections and remap global YOLO classes to GDRN classes."""
    if det_out is None or det_out[0] is None:
        return None
    dets = det_out[0].detach().clone()
    if dets.numel() == 0:
        return None

    selected_rows = []
    model_class_by_obj_id = {
        int(obj_id): class_id for class_id, obj_id in enumerate(model_obj_ids)
    }
    for obj_id in obj_ids:
        cls_id = int(obj_id) - 1
        per_object = dets[dets[:, 6].to(torch.long) == cls_id]
        if per_object.numel() == 0:
            continue
        ranked = []
        for idx in range(per_object.shape[0]):
            det_row = per_object[idx].detach().cpu().numpy()
            score = score_extra_detection_row(det_row, obj_id, tracks, priors, image_hw, args)
            ranked.append((score, idx))
        ranked.sort(key=lambda item: item[0], reverse=True)
        keep = [idx for _, idx in ranked[: max(int(args.extra_max_input_dets), 1)]]
        selected_object_rows = per_object[keep]
        selected_object_rows[:, 6] = float(model_class_by_obj_id[int(obj_id)])
        selected_rows.append(selected_object_rows)

    if not selected_rows:
        return None
    selected = torch.cat(selected_rows, dim=0)
    return [selected]


def filter_orange_for_gdrn(det_out):
    if det_out is None or det_out[0] is None:
        return None
    dets = det_out[0].detach().clone()
    if dets.numel() == 0:
        return None
    keep = dets[:, 6].to(torch.long) == ORANGE_CLS_ID
    orange = dets[keep]
    if orange.numel() == 0:
        return None
    scores = orange[:, 4] * orange[:, 5]
    orange = orange[torch.argsort(scores, descending=True)]
    orange[:, 6] = 0
    return [orange]


def filter_single_object_for_gdrn(det_out, obj_id, tracks, priors, image_hw, args):
    if det_out is None or det_out[0] is None:
        return None
    dets = det_out[0].detach().clone()
    if dets.numel() == 0:
        return None
    cls_id = int(obj_id) - 1
    selected = dets[dets[:, 6].to(torch.long) == cls_id]
    if selected.numel() == 0:
        return None

    ranked = []
    for idx in range(selected.shape[0]):
        det_row = selected[idx].detach().cpu().numpy()
        ranked.append((score_extra_detection_row(det_row, obj_id, tracks, priors, image_hw, args), idx))
    ranked.sort(key=lambda item: item[0], reverse=True)
    keep_indices = [idx for _, idx in ranked[: max(int(args.extra_max_input_dets), 1)]]
    selected = selected[keep_indices]
    selected[:, 6] = 0
    return [selected]


def apply_detection_hysteresis(det_out, tracks, args):
    """Apply score and optional class-label hysteresis to detector outputs."""
    if det_out is None or not det_out or det_out[0] is None or det_out[0].numel() == 0:
        return det_out

    default_entry_threshold = float(args.det_score_thr)
    default_continuation_threshold = (
        default_entry_threshold
        if args.det_track_score_thr is None
        else float(args.det_track_score_thr)
    )

    confirmed_tracks = [
        track
        for track in tracks
        if int(track["hits"]) >= int(args.track_min_hits)
        and int(track["missed"]) <= int(args.track_max_missed)
    ]
    detections = [detection.clone() for detection in det_out[0]]
    detections = stabilize_confusion_group_detections(
        detections,
        confirmed_tracks,
        args,
    )
    kept = []
    for detection in detections:
        score = float(detection[4].item() * detection[5].item())
        obj_id = int(detection[6].item()) + 1
        entry_threshold = float(
            args.det_score_overrides.get(obj_id, default_entry_threshold)
        )
        continuation_threshold = float(
            args.det_track_score_overrides.get(
                obj_id,
                min(default_continuation_threshold, entry_threshold),
            )
        )
        if score < continuation_threshold:
            continue
        bbox = detection[:4].detach().cpu().numpy().astype(np.float32)
        continuation_candidate = {"obj_id": obj_id, "bbox": bbox}
        matches_confirmed_class = any(
            compute_track_match_score(
                track,
                continuation_candidate,
                min_iou=float(args.track_min_iou),
                max_center_dist=float(args.track_max_center_dist),
            )
            is not None
            for track in confirmed_tracks
        )
        if score < entry_threshold and not matches_confirmed_class:
            continue

        kept.append(detection)

    if not kept:
        return [None]
    return [torch.stack(kept)]


def stabilize_confusion_group_detections(detections, confirmed_tracks, args):
    groups = parse_class_hysteresis_groups(args.class_hysteresis_groups)
    if not groups or not detections:
        return detections

    suppressed = set()
    assigned = set()
    for group in groups:
        group_tracks = sorted(
            (track for track in confirmed_tracks if int(track["obj_id"]) in group),
            key=lambda track: (int(track["hits"]), -int(track["missed"])),
            reverse=True,
        )
        group_indices = [
            index
            for index, detection in enumerate(detections)
            if int(detection[6].item()) + 1 in group
        ]

        for track in group_tracks:
            eligible = []
            for index in group_indices:
                if index in suppressed or index in assigned:
                    continue
                detection = detections[index]
                bbox = detection[:4].detach().cpu().numpy().astype(np.float32)
                spatial_score = compute_cross_class_spatial_score(
                    track,
                    bbox,
                    min_iou=float(args.class_hysteresis_min_iou),
                    max_center_dist=float(args.class_hysteresis_max_center_dist),
                )
                if spatial_score is None:
                    continue
                obj_id = int(detection[6].item()) + 1
                det_score = float(detection[4].item() * detection[5].item())
                same_class_bonus = 2.0 if obj_id == int(track["obj_id"]) else 0.0
                eligible.append(
                    (same_class_bonus + spatial_score + 0.05 * det_score, index)
                )

            if not eligible:
                continue
            _, selected_index = max(eligible, key=lambda item: item[0])
            assigned.add(selected_index)
            selected = detections[selected_index]
            observed_obj_id = int(selected[6].item()) + 1
            previous_obj_id = int(track["obj_id"])

            selected_bbox = selected[:4].detach().cpu().numpy().astype(np.float32)
            for _, other_index in eligible:
                if other_index == selected_index:
                    continue
                other = detections[other_index]
                other_obj_id = int(other[6].item()) + 1
                if other_obj_id == observed_obj_id:
                    continue
                other_bbox = other[:4].detach().cpu().numpy().astype(np.float32)
                if compute_bbox_iou(selected_bbox, other_bbox) >= float(
                    args.class_hysteresis_duplicate_iou
                ):
                    suppressed.add(other_index)

            if observed_obj_id == previous_obj_id:
                track["pending_class_obj_id"] = None
                track["pending_class_count"] = 0
                continue

            # A tracked physical instance cannot turn into another class. Once
            # its identity has accumulated enough evidence, keep that identity
            # until the track expires and a genuinely new track is created.
            if int(args.class_lock_min_hits) > 0 and int(track["hits"]) >= int(
                args.class_lock_min_hits
            ):
                selected[6] = previous_obj_id - 1
                track["pending_class_obj_id"] = None
                track["pending_class_count"] = 0
                continue

            if track.get("pending_class_obj_id") == observed_obj_id:
                track["pending_class_count"] = int(
                    track.get("pending_class_count", 0)
                ) + 1
            else:
                track["pending_class_obj_id"] = observed_obj_id
                track["pending_class_count"] = 1

            if int(track["pending_class_count"]) < int(
                args.class_switch_confirm_frames
            ):
                selected[6] = previous_obj_id - 1
            else:
                track["obj_id"] = observed_obj_id
                track["pending_class_obj_id"] = None
                track["pending_class_count"] = 0

        # Before a track exists, avoid creating two identities for essentially
        # the same box solely because class-wise NMS retained two labels.
        remaining = [
            index
            for index in group_indices
            if index not in suppressed and index not in assigned
        ]
        remaining.sort(
            key=lambda index: float(
                detections[index][4].item() * detections[index][5].item()
            ),
            reverse=True,
        )
        for pos, index in enumerate(remaining):
            if index in suppressed:
                continue
            bbox = detections[index][:4].detach().cpu().numpy().astype(np.float32)
            obj_id = int(detections[index][6].item()) + 1
            for other_index in remaining[pos + 1 :]:
                if other_index in suppressed:
                    continue
                other_obj_id = int(detections[other_index][6].item()) + 1
                if other_obj_id == obj_id:
                    continue
                other_bbox = (
                    detections[other_index][:4]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                if compute_bbox_iou(bbox, other_bbox) >= float(
                    args.class_hysteresis_duplicate_iou
                ):
                    suppressed.add(other_index)

    return [
        detection
        for index, detection in enumerate(detections)
        if index not in suppressed
    ]


def parse_class_hysteresis_groups(value):
    if not value:
        return []
    groups = []
    for raw_group in value.split(";"):
        group = {int(item) for item in raw_group.split(",") if item.strip()}
        if len(group) >= 2:
            groups.append(group)
    return groups


def parse_object_value_map(value, value_type=float):
    if not value:
        return {}
    parsed = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            obj_id_text, object_value_text = item.split(":", 1)
            parsed[int(obj_id_text)] = value_type(object_value_text)
        except ValueError as exc:
            raise ValueError(
                f"Invalid per-object value '{item}'; expected OBJ_ID:VALUE"
            ) from exc
    return parsed


def limit_detections_per_object(det_out, object_limits):
    """Keep the highest-scoring detections for object-specific limits."""
    if (
        not object_limits
        or det_out is None
        or not det_out
        or det_out[0] is None
        or det_out[0].numel() == 0
    ):
        return det_out

    detections = det_out[0]
    keep_indices = []
    class_ids = detections[:, 6].to(torch.long)
    for cls_id in torch.unique(class_ids).tolist():
        class_indices = torch.nonzero(
            class_ids == int(cls_id), as_tuple=False
        ).flatten()
        obj_id = int(cls_id) + 1
        limit = object_limits.get(obj_id)
        if limit is not None and class_indices.numel() > int(limit):
            scores = detections[class_indices, 4] * detections[class_indices, 5]
            ranked = torch.argsort(scores, descending=True)
            class_indices = class_indices[ranked[: int(limit)]]
        keep_indices.extend(int(index) for index in class_indices.tolist())

    if not keep_indices:
        return [None]
    keep_indices.sort()
    return [detections[keep_indices]]


def rescue_orange_detections_from_apple(det_out, image, args):
    stats = {"apple_candidates": 0, "relabelled": 0}
    if not args.orange_apple_color_rescue or det_out is None or det_out[0] is None:
        return det_out, stats

    image_h, image_w = image.shape[:2]
    for detection in det_out[0]:
        if int(detection[6].item()) + 1 != 27:
            continue
        stats["apple_candidates"] += 1
        x1, y1, x2, y2 = detection[:4].detach().cpu().numpy()
        width = max(float(x2 - x1), 1.0)
        height = max(float(y2 - y1), 1.0)
        inset_x = 0.10 * width
        inset_y = 0.10 * height
        ix1 = max(0, min(int(round(x1 + inset_x)), image_w - 1))
        iy1 = max(0, min(int(round(y1 + inset_y)), image_h - 1))
        ix2 = max(ix1 + 1, min(int(round(x2 - inset_x)), image_w))
        iy2 = max(iy1 + 1, min(int(round(y2 - inset_y)), image_h))
        crop = image[iy1:iy2, ix1:ix2]
        if crop.size == 0:
            continue

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        colored = (saturation >= 80) & (value >= 60)
        colored_count = int(np.count_nonzero(colored))
        if colored_count < max(20, int(0.20 * colored.size)):
            continue
        orange = colored & (hue >= 3) & (hue <= 20)
        green = colored & (hue >= 30) & (hue <= 90)
        orange_fraction = float(np.count_nonzero(orange)) / colored_count
        green_fraction = float(np.count_nonzero(green)) / colored_count
        if (
            orange_fraction >= float(args.orange_color_min_fraction)
            and green_fraction <= float(args.orange_color_max_green_fraction)
        ):
            detection[6] = float(ORANGE_CLS_ID)
            stats["relabelled"] += 1
    return det_out, stats


def get_display_tracks_with_overrides(tracks, hold_frames, min_hits, hold_overrides):
    return [
        track
        for track in tracks
        if int(track["hits"]) >= int(min_hits)
        and int(track["missed"])
        <= int(hold_overrides.get(int(track["obj_id"]), hold_frames))
    ]


def apply_local_z_pose_flips(results, obj_ids):
    if not obj_ids:
        return 0
    local_flip = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
    count = 0
    for result in results:
        if int(result["obj_id"]) not in obj_ids:
            continue
        result["R"] = (
            np.asarray(result["R"], dtype=np.float32).reshape(3, 3) @ local_flip
        ).astype(np.float32)
        result["pose_direction_flip"] = "local_z_180"
        count += 1
    return count


def correct_lying_pear_direction(results, table_plane, max_upright_cos):
    """Resolve pear direction while preserving lying versus upright tilt."""
    stats = {
        "eligible": 0,
        "corrected": 0,
        "lying_corrected": 0,
        "inverted_upright_corrected": 0,
    }
    if table_plane is None:
        return stats
    normal = np.asarray(table_plane["normal"], dtype=np.float64).reshape(3)
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    table_half_turn = rotation_about_axis(normal, np.pi)
    for result in results:
        if int(result["obj_id"]) != 30:
            continue
        stats["eligible"] += 1
        rotation = np.asarray(result["R"], dtype=np.float64).reshape(3, 3)
        semantic_up = rotation[:, 1]
        signed_upright_cos = float(semantic_up @ normal)
        upright_cos = abs(signed_upright_cos)
        if upright_cos <= float(max_upright_cos):
            corrected_rotation = table_half_turn @ rotation
            method = "table_normal_180_lying"
            stats["lying_corrected"] += 1
        elif signed_upright_cos < 0.0:
            local_z_half_turn = np.diag([-1.0, -1.0, 1.0])
            corrected_rotation = rotation @ local_z_half_turn
            method = "local_z_180_inverted_upright"
            stats["inverted_upright_corrected"] += 1
        else:
            continue
        result["R"] = corrected_rotation.astype(np.float32)
        result["pear_direction_correction"] = {
            "method": method,
            "signed_upright_cos": signed_upright_cos,
            "upright_cos": upright_cos,
        }
        stats["corrected"] += 1
    return stats


def add_detection_supported_pose_holds(
    candidates,
    tracks,
    det_out,
    obj_ids,
    predictor,
    mesh_vertices_cache,
    depth_raw,
    depth_scale_m,
    camera_K,
    pose_growth_overrides,
    default_growth,
    max_center_offset,
    min_iou,
    args,
):
    stats = {"eligible": 0, "accepted": 0, "rejected": 0}
    if not obj_ids or det_out is None or det_out[0] is None:
        return stats

    used_track_ids = set()
    for detection in det_out[0]:
        obj_id = int(detection[6].item()) + 1
        if obj_id not in obj_ids:
            continue
        det_bbox = detection[:4].detach().cpu().numpy().astype(np.float32)
        if any(
            int(candidate["obj_id"]) == obj_id
            and compute_bbox_iou(candidate["bbox"], det_bbox) >= float(args.track_min_iou)
            for candidate in candidates
        ):
            continue

        stub = {"obj_id": obj_id, "bbox": det_bbox}
        matches = []
        for track in tracks:
            if int(track["obj_id"]) != obj_id or int(track["hits"]) < int(args.track_min_hits):
                continue
            if int(track["track_id"]) in used_track_ids:
                continue
            match_score = compute_track_match_score(
                track,
                stub,
                min_iou=float(args.track_min_iou),
                max_center_dist=float(args.track_max_center_dist),
            )
            if match_score is not None:
                matches.append((float(match_score), track))
        if not matches:
            continue

        _, track = max(matches, key=lambda item: item[0])
        stats["eligible"] += 1
        held_result = {
            "obj_id": obj_id,
            "score": float(detection[4].item() * detection[5].item()),
            "bbox_est": det_bbox,
            "R": np.asarray(track["smooth_R"], dtype=np.float32).copy(),
            "t": np.asarray(track["smooth_t"], dtype=np.float32).copy(),
        }
        refine_pose_translations_from_sensor_depth(
            [held_result],
            depth_raw,
            depth_scale_m,
            camera_K,
            mesh_vertices_cache,
            allowed_obj_ids={obj_id},
        )
        filtered, _ = filter_pose_results(
            [held_result],
            mesh_vertices_cache,
            camera_K,
            max_growth=float(pose_growth_overrides.get(obj_id, default_growth)),
            max_center_offset=float(max_center_offset),
            min_iou=float(min_iou),
        )
        if not filtered:
            stats["rejected"] += 1
            continue
        candidate = detection_to_candidate(
            filtered[0], predictor, mesh_vertices_cache, camera_K
        )
        if candidate is None:
            stats["rejected"] += 1
            continue
        candidate["detection_pose_hold"] = True
        candidates.append(candidate)
        used_track_ids.add(int(track["track_id"]))
        stats["accepted"] += 1
    return stats


def compute_cross_class_spatial_score(track, bbox, min_iou, max_center_dist):
    track_bbox = np.asarray(track["bbox"], dtype=np.float32)
    bbox = np.asarray(bbox, dtype=np.float32)
    bbox_iou = compute_bbox_iou(track_bbox, bbox)
    track_center = 0.5 * (track_bbox[:2] + track_bbox[2:])
    bbox_center = 0.5 * (bbox[:2] + bbox[2:])
    track_w = max(float(track_bbox[2] - track_bbox[0]), 1.0)
    track_h = max(float(track_bbox[3] - track_bbox[1]), 1.0)
    norm = max(float(np.hypot(track_w, track_h)), 1.0)
    center_dist = float(np.linalg.norm(track_center - bbox_center)) / norm
    if bbox_iou < min_iou or center_dist > max_center_dist:
        return None
    return bbox_iou - 0.5 * center_dist


def build_direct_pose_alternatives(cur_res, out_dict, pnp_obj_ids):
    """Recover direct GDRN poses before selectively replacing them with PnP."""
    if not pnp_obj_ids:
        return {}
    alternatives = {}
    for index, result in enumerate(cur_res):
        if int(result["obj_id"]) not in pnp_obj_ids:
            continue
        direct = dict(result)
        direct["R"] = out_dict["rot"][index].detach().cpu().numpy()
        direct["t"] = out_dict["trans"][index].detach().cpu().numpy()
        alternatives[index] = direct
    return alternatives


def refine_direct_poses_local_pnp(
    cur_res,
    data,
    out_dict,
    predictor,
    obj_ids,
    max_angle_deg,
    min_improvement,
    max_points,
):
    """Apply a bounded LM refinement initialized at the direct GDRN pose."""
    stats = {"eligible": 0, "accepted": 0, "rejected_angle": 0, "rejected_quality": 0}
    if not obj_ids or not cur_res:
        return stats

    cfg = predictor.cfg
    xyz = get_out_coor(
        cfg,
        out_dict["coor_x"].detach(),
        out_dict["coor_y"].detach(),
        out_dict["coor_z"].detach(),
    ).detach().cpu().numpy()
    masks = get_out_mask(cfg, out_dict["mask"].detach()).detach().cpu().numpy()
    mask_threshold = float(cfg.MODEL.POSE_NET.GEO_HEAD.MASK_THR_TEST)
    max_angle_rad = np.radians(float(max_angle_deg))

    for index, result in enumerate(cur_res):
        obj_id = int(result["obj_id"])
        if obj_id not in obj_ids:
            continue
        stats["eligible"] += 1
        xyz_i = xyz[index].transpose(1, 2, 0).copy()
        mask_i = np.squeeze(masks[index])
        coord_2d_i = (
            data["roi_coord_2d"][index].detach().cpu().numpy().transpose(1, 2, 0)
        )
        image_points, model_points = get_img_model_points_with_coords2d(
            mask_i,
            xyz_i,
            coord_2d_i,
            im_H=int(data["im_H"][index].item()),
            im_W=int(data["im_W"][index].item()),
            extent=data["roi_extent"][index].detach().cpu().numpy(),
            mask_thr=mask_threshold,
        )
        if len(image_points) < 6:
            stats["rejected_quality"] += 1
            continue
        if len(image_points) > int(max_points):
            keep = np.linspace(
                0, len(image_points) - 1, int(max_points), dtype=np.int64
            )
            image_points = image_points[keep]
            model_points = model_points[keep]

        camera_matrix = data["cam"][index].detach().cpu().numpy().astype(np.float64)
        rotation_initial = np.asarray(result["R"], dtype=np.float64).reshape(3, 3)
        translation_initial = np.asarray(result["t"], dtype=np.float64).reshape(3, 1)
        rvec_initial, _ = cv2.Rodrigues(rotation_initial)

        def median_reprojection(rotation_vector, translation_vector):
            projected, _ = cv2.projectPoints(
                model_points.astype(np.float64),
                rotation_vector,
                translation_vector,
                camera_matrix,
                None,
            )
            residual = projected.reshape(-1, 2) - image_points.astype(np.float64)
            return float(np.median(np.linalg.norm(residual, axis=1)))

        error_before = median_reprojection(rvec_initial, translation_initial)
        model_points_f64 = model_points.astype(np.float64)
        image_points_f64 = image_points.astype(np.float64)

        def residual(parameters):
            delta_rotation, _ = cv2.Rodrigues(parameters[:3])
            candidate_rotation = delta_rotation @ rotation_initial
            candidate_rvec, _ = cv2.Rodrigues(candidate_rotation)
            nuisance_translation = translation_initial + parameters[3:].reshape(3, 1)
            projected, _ = cv2.projectPoints(
                model_points_f64,
                candidate_rvec,
                nuisance_translation,
                camera_matrix,
                None,
            )
            return (projected.reshape(-1, 2) - image_points_f64).reshape(-1)

        translation_bound_m = 0.025
        bounds_lower = np.array(
            [-max_angle_rad] * 3 + [-translation_bound_m] * 3,
            dtype=np.float64,
        )
        bounds_upper = -bounds_lower
        try:
            optimized = least_squares(
                residual,
                np.zeros(6, dtype=np.float64),
                bounds=(bounds_lower, bounds_upper),
                loss="soft_l1",
                f_scale=3.0,
                max_nfev=15,
            )
        except (ValueError, np.linalg.LinAlgError):
            stats["rejected_quality"] += 1
            continue
        delta_rvec = optimized.x[:3]
        delta_norm = float(np.linalg.norm(delta_rvec))
        if delta_norm > max_angle_rad:
            delta_rvec *= max_angle_rad / delta_norm
        delta_rotation, _ = cv2.Rodrigues(delta_rvec)
        rotation_refined = delta_rotation @ rotation_initial
        rvec_refined, _ = cv2.Rodrigues(rotation_refined)
        nuisance_translation = translation_initial + optimized.x[3:].reshape(3, 1)
        angle_change = rotation_angle_rad(rotation_initial, rotation_refined)
        if not np.isfinite(angle_change) or angle_change > max_angle_rad + 1e-6:
            stats["rejected_angle"] += 1
            continue
        error_after = median_reprojection(rvec_refined, nuisance_translation)
        required_error = error_before * (1.0 - float(min_improvement))
        if not np.isfinite(error_after) or error_after >= required_error:
            stats["rejected_quality"] += 1
            continue

        result["R"] = rotation_refined.astype(np.float32)
        result["t"] = translation_initial.reshape(3).astype(np.float32)
        result["local_pnp_refinement"] = {
            "accepted": True,
            "rotation_change_deg": float(np.degrees(angle_change)),
            "median_reprojection_before_px": error_before,
            "median_reprojection_after_px": error_after,
            "num_points": int(len(image_points)),
            "translation_applied": False,
        }
        result["pose_source"] = "direct_gdrn+bounded_local_xyz"
        stats["accepted"] += 1
    return stats


def pose_projection_quality(result, vertices, K):
    """Score a pose using only detector/projection consistency; larger is better."""
    points_2d = project_pose_points(
        K=K,
        R=result["R"],
        t=result["t"],
        vertices=vertices,
    )
    pose_bbox = compute_points_bbox(points_2d)
    if pose_bbox is None:
        return -np.inf

    det_bbox = np.asarray(result["bbox_est"], dtype=np.float32)
    det_w = max(float(det_bbox[2] - det_bbox[0]), 1.0)
    det_h = max(float(det_bbox[3] - det_bbox[1]), 1.0)
    pose_w = max(float(pose_bbox[2] - pose_bbox[0]), 1.0)
    pose_h = max(float(pose_bbox[3] - pose_bbox[1]), 1.0)
    det_diag = max(float(np.hypot(det_w, det_h)), 1.0)
    center_offset = float(
        np.linalg.norm(
            0.5 * (pose_bbox[:2] + pose_bbox[2:])
            - 0.5 * (det_bbox[:2] + det_bbox[2:])
        )
        / det_diag
    )
    scale_penalty = abs(float(np.log(pose_w / det_w))) + abs(
        float(np.log(pose_h / det_h))
    )
    return 2.0 * compute_bbox_iou(det_bbox, pose_bbox) - center_offset - scale_penalty


def apply_pnp_direct_fallback(
    cur_res,
    direct_alternatives,
    mesh_vertices_cache,
    K,
    allowed_obj_ids=None,
):
    fallback_count = 0
    for index, direct in direct_alternatives.items():
        pnp = cur_res[index]
        if (
            allowed_obj_ids is not None
            and int(pnp["obj_id"]) not in allowed_obj_ids
        ):
            pnp["pose_source"] = "pnp"
            continue
        vertices = mesh_vertices_cache.get(int(pnp["obj_id"]))
        if vertices is None:
            continue
        if pose_projection_quality(direct, vertices, K) > pose_projection_quality(
            pnp, vertices, K
        ):
            direct["pose_source"] = "direct_gdrn_fallback"
            cur_res[index] = direct
            fallback_count += 1
        else:
            pnp["pose_source"] = "pnp"
    return fallback_count


def estimate_table_plane_from_depth(depth_raw, depth_scale_m, K, roi_xyxy):
    """Estimate the dominant tabletop plane as n.x + d = 0, with n facing the camera."""
    if depth_raw is None or depth_scale_m is None:
        return None
    image_h, image_w = depth_raw.shape[:2]
    if roi_xyxy is None:
        x1, y1, x2, y2 = 0, 0, image_w, image_h
    else:
        x1, y1, x2, y2 = roi_xyxy

    stride = max(4, int(round(min(x2 - x1, y2 - y1) / 90.0)))
    ys, xs = np.mgrid[y1:y2:stride, x1:x2:stride]
    z = depth_raw[ys, xs].astype(np.float64) * float(depth_scale_m)
    valid = np.isfinite(z) & (z > 0.25) & (z < 2.5)
    if int(np.count_nonzero(valid)) < 500:
        return None

    xs = xs[valid].astype(np.float64)
    ys = ys[valid].astype(np.float64)
    z = z[valid]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    points = np.column_stack(((xs - cx) * z / fx, (ys - cy) * z / fy, z))

    rng = np.random.default_rng(4107)
    best_mask = None
    best_count = 0
    threshold_m = 0.008
    for _ in range(160):
        sample = points[rng.choice(points.shape[0], size=3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = float(np.linalg.norm(normal))
        if norm < 1e-8:
            continue
        normal /= norm
        if abs(float(normal[2])) < 0.35:
            continue
        offset = -float(normal @ sample[0])
        mask = np.abs(points @ normal + offset) < threshold_m
        count = int(np.count_nonzero(mask))
        if count > best_count:
            best_count = count
            best_mask = mask
    if best_mask is None or best_count < max(250, int(0.18 * points.shape[0])):
        return None

    inliers = points[best_mask]
    center = np.mean(inliers, axis=0)
    _, _, vh = np.linalg.svd(inliers - center, full_matrices=False)
    normal = vh[-1]
    normal /= np.linalg.norm(normal)
    if normal[2] > 0.0:
        normal = -normal
    offset = -float(normal @ center)
    residual = np.abs(inliers @ normal + offset)
    return {
        "normal": normal.astype(np.float64),
        "offset": offset,
        "inliers": int(inliers.shape[0]),
        "residual_median": float(np.median(residual)),
    }


def apply_ycbv_table_support_filter(
    results,
    direct_alternatives,
    obj_ids,
    table_plane,
    mesh_vertices_cache,
    max_gap,
    max_penetration,
    max_center_height,
    fallback_to_direct,
):
    """Reject unsupported YCBV poses, retaining PnP whenever it is plausible."""
    stats = {
        "eligible": 0,
        "kept_pnp": 0,
        "direct_fallback": 0,
        "rejected_gap": 0,
        "rejected_penetration": 0,
        "rejected_center_height": 0,
        "missing_mesh": 0,
    }
    if table_plane is None or not obj_ids:
        return list(results), stats

    normal = np.asarray(table_plane["normal"], dtype=np.float64).reshape(3)
    offset = float(table_plane["offset"])

    def support_status(result, vertices):
        rotation = np.asarray(result["R"], dtype=np.float64).reshape(3, 3)
        translation = np.asarray(result["t"], dtype=np.float64).reshape(3)
        points_camera = np.asarray(vertices, dtype=np.float64) @ rotation.T + translation
        distances = points_camera @ normal + offset
        bottom_distance = float(np.quantile(distances, 0.01))
        center_height = float(normal @ translation + offset)
        if center_height > float(max_center_height):
            return False, "center_height", bottom_distance, center_height
        if bottom_distance > float(max_gap):
            return False, "gap", bottom_distance, center_height
        if bottom_distance < -float(max_penetration):
            return False, "penetration", bottom_distance, center_height
        return True, "ok", bottom_distance, center_height

    kept = []
    for index, result in enumerate(results):
        obj_id = int(result["obj_id"])
        if obj_id not in obj_ids:
            kept.append(result)
            continue
        stats["eligible"] += 1
        vertices = mesh_vertices_cache.get(obj_id)
        if vertices is None:
            stats["missing_mesh"] += 1
            kept.append(result)
            continue

        valid, reason, bottom_distance, center_height = support_status(
            result, vertices
        )
        result["table_support"] = {
            "valid": bool(valid),
            "bottom_distance_m": bottom_distance,
            "center_height_m": center_height,
        }
        if valid:
            result["pose_source"] = result.get("pose_source", "pnp")
            stats["kept_pnp"] += 1
            kept.append(result)
            continue

        direct = direct_alternatives.get(index) if fallback_to_direct else None
        if direct is not None:
            direct_valid, _, direct_bottom, direct_center = support_status(
                direct, vertices
            )
            if direct_valid:
                direct["pose_source"] = "direct_gdrn_table_fallback"
                direct["table_support"] = {
                    "valid": True,
                    "bottom_distance_m": direct_bottom,
                    "center_height_m": direct_center,
                    "replaced_pnp_reason": reason,
                }
                stats["direct_fallback"] += 1
                kept.append(direct)
                continue

        stats[f"rejected_{reason}"] += 1

    return kept, stats


def build_stable_pose_cache(mesh_vertices_cache, obj_ids):
    if not obj_ids:
        return {}
    import trimesh

    cache = {}
    for obj_id in sorted(obj_ids):
        vertices = mesh_vertices_cache.get(int(obj_id))
        if vertices is None or len(vertices) < 4:
            continue
        hull = trimesh.Trimesh(vertices=np.asarray(vertices), process=False).convex_hull
        transforms, probabilities = hull.compute_stable_poses(
            n_samples=1,
            sigma=0.0,
        )
        keep = [
            (transform[:3, :3].astype(np.float64), float(probability))
            for transform, probability in zip(transforms, probabilities)
            if float(probability) >= 0.04
        ][:6]
        if keep:
            cache[int(obj_id)] = keep
    return cache


def rotation_angle_rad(rotation_a, rotation_b):
    delta = np.asarray(rotation_a).T @ np.asarray(rotation_b)
    cosine = np.clip((float(np.trace(delta)) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.arccos(cosine))


def rotation_about_axis(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return (
        np.eye(3)
        + np.sin(angle) * skew
        + (1.0 - np.cos(angle)) * (skew @ skew)
    )


def find_matching_pose_track(result, tracks, min_iou, max_center_dist):
    if not tracks:
        return None
    candidate = {
        "obj_id": int(result["obj_id"]),
        "bbox": np.asarray(result["bbox_est"], dtype=np.float32),
    }
    matches = []
    for track in tracks:
        score = compute_track_match_score(
            track,
            candidate,
            min_iou=float(min_iou),
            max_center_dist=float(max_center_dist),
        )
        if score is not None:
            matches.append((float(score), track))
    if not matches:
        return None
    return max(matches, key=lambda item: item[0])[1]


def apply_stable_support_prior(
    results,
    obj_ids,
    stable_pose_cache,
    table_plane,
    mesh_vertices_cache,
    K,
    tracks,
    track_min_iou,
    track_max_center_dist,
    max_center_height,
    max_translation_shift,
    max_quality_drop,
    temporal_weight,
    max_rotation_jump_deg,
    temporal_weight_overrides=None,
    max_rotation_jump_overrides=None,
):
    stats = {"eligible": 0, "accepted": 0, "fallback": 0}
    if table_plane is None or not obj_ids:
        return stats

    normal = np.asarray(table_plane["normal"], dtype=np.float64)
    offset = float(table_plane["offset"])
    camera_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    table_x = camera_x - normal * float(camera_x @ normal)
    if np.linalg.norm(table_x) < 1e-6:
        table_x = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        table_x -= normal * float(table_x @ normal)
    table_x /= np.linalg.norm(table_x)
    table_y = np.cross(normal, table_x)
    table_y /= np.linalg.norm(table_y)
    table_to_camera = np.column_stack((table_x, table_y, normal))
    yaw_angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)

    for result in results:
        obj_id = int(result["obj_id"])
        object_temporal_weight = float(
            (temporal_weight_overrides or {}).get(obj_id, temporal_weight)
        )
        object_max_rotation_jump_deg = float(
            (max_rotation_jump_overrides or {}).get(
                obj_id, max_rotation_jump_deg
            )
        )
        stable_poses = stable_pose_cache.get(obj_id)
        vertices = mesh_vertices_cache.get(obj_id)
        if obj_id not in obj_ids or not stable_poses or vertices is None:
            continue
        support_vertices = np.asarray(vertices, dtype=np.float64)
        if len(support_vertices) > 512:
            sample_indices = np.linspace(
                0, len(support_vertices) - 1, 512, dtype=np.int64
            )
            support_vertices = support_vertices[sample_indices]

        raw_rotation = np.asarray(result["R"], dtype=np.float64).reshape(3, 3)
        raw_translation = np.asarray(result["t"], dtype=np.float64).reshape(3)
        center_height = float(normal @ raw_translation + offset)
        if not (-0.03 <= center_height <= float(max_center_height)):
            continue
        stats["eligible"] += 1
        raw_quality = pose_projection_quality(result, vertices, K)
        matched_track = find_matching_pose_track(
            result,
            tracks,
            min_iou=track_min_iou,
            max_center_dist=track_max_center_dist,
        )
        reference_rotation = raw_rotation
        mature_track = False
        if matched_track is not None:
            reference_rotation = np.asarray(
                matched_track["smooth_R"], dtype=np.float64
            ).reshape(3, 3)
            mature_track = int(matched_track["hits"]) >= 2
        best = None

        for stable_rotation, probability in stable_poses:
            base_rotation = table_to_camera @ stable_rotation
            for angle in yaw_angles:
                candidate_rotation = rotation_about_axis(normal, angle) @ base_rotation
                raw_angle = rotation_angle_rad(raw_rotation, candidate_rotation)
                temporal_angle = rotation_angle_rad(
                    reference_rotation, candidate_rotation
                )
                if mature_track and np.degrees(temporal_angle) > float(
                    object_max_rotation_jump_deg
                ):
                    continue
                points_camera = (
                    support_vertices @ candidate_rotation.T
                    + raw_translation.reshape(1, 3)
                )
                support_distance = float(
                    np.quantile(points_camera @ normal + offset, 0.01)
                )
                translation_shift = -support_distance
                if abs(translation_shift) > float(max_translation_shift):
                    continue
                candidate_translation = raw_translation + translation_shift * normal
                candidate = dict(result)
                candidate["R"] = candidate_rotation.astype(np.float32)
                candidate["t"] = candidate_translation.astype(np.float32)
                quality = pose_projection_quality(candidate, support_vertices, K)
                if not np.isfinite(quality):
                    continue
                score = (
                    quality
                    + 0.10 * np.log(max(probability, 1e-6))
                    - 0.08 * raw_angle
                    - object_temporal_weight * temporal_angle
                )
                if best is None or score > best[0]:
                    best = (
                        score,
                        quality,
                        candidate,
                        probability,
                        raw_angle,
                        temporal_angle,
                        translation_shift,
                    )

        if best is None or best[1] < raw_quality - float(max_quality_drop):
            stats["fallback"] += 1
            continue
        (
            _,
            quality,
            candidate,
            probability,
            raw_angle,
            temporal_angle,
            translation_shift,
        ) = best
        result["R"] = candidate["R"]
        result["t"] = candidate["t"]
        result["stable_support"] = {
            "accepted": True,
            "raw_quality": float(raw_quality),
            "quality": float(quality),
            "probability": float(probability),
            "rotation_change_deg": float(np.degrees(raw_angle)),
            "temporal_rotation_change_deg": float(np.degrees(temporal_angle)),
            "translation_shift_m": float(translation_shift),
        }
        result["pose_source"] = f"{result.get('pose_source', 'gdrn')}+stable_support"
        stats["accepted"] += 1
    return stats


def apply_candidate_rotation_gate(candidates, tracks, obj_ids, args):
    """Hold isolated rotation spikes while allowing sustained real motion."""
    stats = {"eligible": 0, "held": 0, "confirmed": 0}
    if not candidates or not tracks or not obj_ids:
        return stats

    for candidate in candidates:
        obj_id = int(candidate["obj_id"])
        if obj_id not in obj_ids:
            continue
        max_jump = np.radians(
            float(
                args.rotation_gate_max_jump_overrides.get(
                    obj_id, args.rotation_gate_max_jump_deg
                )
            )
        )
        confirm_angle = np.radians(
            float(
                args.rotation_gate_confirm_angle_overrides.get(
                    obj_id, args.rotation_gate_confirm_angle_deg
                )
            )
        )
        confirm_frames = int(
            args.rotation_gate_confirm_frames_overrides.get(
                obj_id, args.rotation_gate_confirm_frames
            )
        )
        result_like = {
            "obj_id": obj_id,
            "bbox_est": candidate["bbox"],
        }
        track = find_matching_pose_track(
            result_like,
            tracks,
            min_iou=float(args.track_min_iou),
            max_center_dist=float(args.track_max_center_dist),
        )
        if track is None or int(track["hits"]) < int(args.track_min_hits):
            continue
        stats["eligible"] += 1
        jump = rotation_angle_rad(track["smooth_R"], candidate["R"])
        if jump <= max_jump:
            track["pending_rotation_R"] = None
            track["pending_rotation_count"] = 0
            continue

        pending_rotation = track.get("pending_rotation_R")
        if pending_rotation is not None and rotation_angle_rad(
            pending_rotation, candidate["R"]
        ) <= confirm_angle:
            track["pending_rotation_count"] = int(
                track.get("pending_rotation_count", 0)
            ) + 1
        else:
            track["pending_rotation_R"] = np.asarray(
                candidate["R"], dtype=np.float32
            ).copy()
            track["pending_rotation_count"] = 1

        if int(track["pending_rotation_count"]) >= confirm_frames:
            track["pending_rotation_R"] = None
            track["pending_rotation_count"] = 0
            stats["confirmed"] += 1
            continue

        candidate["R"] = np.asarray(track["smooth_R"], dtype=np.float32).copy()
        candidate["pose"] = np.eye(4, dtype=np.float32)
        candidate["pose"][:3, :3] = candidate["R"]
        candidate["pose"][:3, 3] = np.asarray(
            candidate["t"], dtype=np.float32
        ).reshape(3)
        stats["held"] += 1
    return stats


def pose_dicts_to_cur_res(pose_dict, det_out, obj_id):
    if not pose_dict or det_out is None or det_out[0] is None:
        return []
    name = "orange"
    if name not in pose_dict:
        return []
    det = det_out[0][0].detach().cpu().numpy()
    pose = pose_dict[name]
    return [
        {
            "obj_id": obj_id,
            "score": float(det[4] * det[5]),
            "bbox_est": det[:4].astype(np.float32),
            "R": pose[:3, :3].astype(np.float32),
            "t": pose[:3, 3].astype(np.float32),
        }
    ]


def keep_bad_orange_pose(cur_res, mesh_vertices_cache, K):
    kept = []
    for res in cur_res:
        vertices = mesh_vertices_cache.get(int(res["obj_id"]))
        if vertices is None:
            continue
        pts_2d = project_pose_points(K=K, R=res["R"], t=res["t"], vertices=vertices)
        if pts_2d.shape[0] < 3:
            continue
        if compute_points_bbox(pts_2d) is None:
            continue
        kept.append(res)
    return kept


def keep_bad_extra_pose(cur_res, mesh_vertices_cache, K):
    kept = []
    for res in cur_res:
        vertices = mesh_vertices_cache.get(int(res["obj_id"]))
        if vertices is None:
            continue
        pts_2d = project_pose_points(K=K, R=res["R"], t=res["t"], vertices=vertices)
        if pts_2d.shape[0] < 3:
            continue
        if compute_points_bbox(pts_2d) is None:
            continue
        kept.append(res)
    return kept


def stabilize_orange_candidate_from_bbox(candidate, K):
    bbox = np.asarray(candidate["bbox"], dtype=np.float32)
    vertices = np.asarray(candidate["vertices"], dtype=np.float32)
    w = max(float(bbox[2] - bbox[0]), 1.0)
    h = max(float(bbox[3] - bbox[1]), 1.0)
    px_diameter = max(w, h)
    mesh_size = np.max(vertices, axis=0) - np.min(vertices, axis=0)
    diameter_m = float(np.max(mesh_size))
    if diameter_m <= 1e-6:
        return candidate

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    f = 0.5 * (fx + fy)
    z = f * diameter_m / px_diameter
    cx = 0.5 * float(bbox[0] + bbox[2])
    cy = 0.5 * float(bbox[1] + bbox[3])
    x = (cx - float(K[0, 2])) * z / fx
    y = (cy - float(K[1, 2])) * z / fy

    stabilized = dict(candidate)
    stabilized["R"] = np.eye(3, dtype=np.float32)
    stabilized["t"] = np.array([x, y, z], dtype=np.float32)
    stabilized["pose"] = np.eye(4, dtype=np.float32)
    stabilized["pose"][:3, :3] = stabilized["R"]
    stabilized["pose"][:3, 3] = stabilized["t"]
    return stabilized


def draw_hull_with_thickness(image, K, track, color, thickness):
    before = image.copy()
    draw_pose_hull(before, K=K, R=track["smooth_R"], t=track["smooth_t"], vertices=track["vertices"], color=color)
    if thickness <= 2:
        image[:] = before
        return image
    pts_2d = project_pose_points(K=K, R=track["smooth_R"], t=track["smooth_t"], vertices=track["vertices"])
    if pts_2d.shape[0] < 3:
        return image
    hull = cv2.convexHull(pts_2d.astype(np.int32))
    cv2.drawContours(image, [hull], -1, color, int(thickness), cv2.LINE_AA)
    return image


def draw_pose_axes(image, K, track, length_scale=0.45, thickness=3):
    vertices = np.asarray(track["vertices"], dtype=np.float32)
    if vertices.size == 0:
        return image
    extent = np.ptp(vertices, axis=0)
    axis_length = max(float(np.max(extent)) * float(length_scale), 0.02)
    axes_3d = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [axis_length, 0.0, 0.0],
            [0.0, axis_length, 0.0],
            [0.0, 0.0, axis_length],
        ],
        dtype=np.float32,
    )
    axes_2d = project_pose_points(
        K=K,
        R=track["smooth_R"],
        t=track["smooth_t"],
        vertices=axes_3d,
    )
    if axes_2d.shape != (4, 2) or not np.isfinite(axes_2d).all():
        return image

    points = np.rint(axes_2d).astype(np.int32)
    origin = tuple(points[0])
    colors = ((0, 0, 255), (0, 255, 0), (255, 0, 0))
    labels = ("X", "Y", "Z")
    line_thickness = max(int(thickness), 1)
    cv2.circle(image, origin, line_thickness + 2, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(image, origin, line_thickness + 2, (0, 0, 0), 1, cv2.LINE_AA)
    for endpoint, color, label in zip(points[1:], colors, labels):
        endpoint_tuple = tuple(endpoint)
        cv2.arrowedLine(
            image,
            origin,
            endpoint_tuple,
            color,
            line_thickness,
            cv2.LINE_AA,
            tipLength=0.18,
        )
        cv2.putText(
            image,
            label,
            (int(endpoint[0]) + 3, int(endpoint[1]) - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            max(1, line_thickness - 1),
            cv2.LINE_AA,
        )
    return image


def main():
    args = parse_args()
    apply_strict_table_tracking_defaults(args)
    args.det_score_overrides = parse_object_value_map(
        args.det_score_overrides, value_type=float
    )
    args.det_track_score_overrides = parse_object_value_map(
        args.det_track_score_overrides, value_type=float
    )
    pose_growth_overrides = parse_object_value_map(
        args.pose_growth_overrides, value_type=float
    )
    track_hold_overrides = parse_object_value_map(
        args.track_hold_overrides, value_type=int
    )
    detection_pose_hold_obj_ids = parse_obj_id_csv(
        args.detection_pose_hold_obj_ids
    )
    local_z_flip_obj_ids = parse_obj_id_csv(args.local_z_flip_obj_ids)
    mesh_x_scale_overrides = parse_object_value_map(
        args.mesh_x_scale_overrides, value_type=float
    )
    mesh_scale_overrides = parse_object_value_map(
        args.mesh_scale_overrides, value_type=float
    )
    stable_temporal_weight_overrides = parse_object_value_map(
        args.stable_support_temporal_weight_overrides, value_type=float
    )
    stable_max_rotation_jump_overrides = parse_object_value_map(
        args.stable_support_max_rotation_jump_overrides, value_type=float
    )
    args.translation_ema_overrides = parse_object_value_map(
        args.translation_ema_overrides, value_type=float
    )
    args.rotation_slerp_overrides = parse_object_value_map(
        args.rotation_slerp_overrides, value_type=float
    )
    args.rotation_gate_max_jump_overrides = parse_object_value_map(
        args.rotation_gate_max_jump_overrides, value_type=float
    )
    args.rotation_gate_confirm_frames_overrides = parse_object_value_map(
        args.rotation_gate_confirm_frames_overrides, value_type=int
    )
    args.rotation_gate_confirm_angle_overrides = parse_object_value_map(
        args.rotation_gate_confirm_angle_overrides, value_type=float
    )
    max_dets_per_object_overrides = parse_object_value_map(
        args.max_dets_per_object_overrides, value_type=int
    )
    if any(value < 0.0 for value in pose_growth_overrides.values()):
        raise ValueError("--pose-growth-overrides values must be non-negative")
    if any(value < 0 for value in track_hold_overrides.values()):
        raise ValueError("--track-hold-overrides values must be non-negative")
    if any(value <= 0.0 for value in mesh_x_scale_overrides.values()):
        raise ValueError("--mesh-x-scale-overrides values must be positive")
    if any(value <= 0.0 for value in mesh_scale_overrides.values()):
        raise ValueError("--mesh-scale-overrides values must be positive")
    for obj_id, value in args.det_score_overrides.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError("--det-score-overrides values must be in [0, 1]")
        continuation = args.det_track_score_overrides.get(
            obj_id,
            args.det_track_score_thr
            if args.det_track_score_thr is not None
            else value,
        )
        if not 0.0 <= continuation <= value:
            raise ValueError(
                "Each detector continuation threshold must be in [0, entry threshold]"
            )
    if any(
        obj_id not in args.det_score_overrides
        for obj_id in args.det_track_score_overrides
    ):
        raise ValueError(
            "--det-track-score-overrides IDs must also appear in --det-score-overrides"
        )
    if any(value <= 0 for value in max_dets_per_object_overrides.values()):
        raise ValueError("--max-dets-per-object-overrides values must be positive")
    for name, values in (
        ("--translation-ema-overrides", args.translation_ema_overrides),
        ("--rotation-slerp-overrides", args.rotation_slerp_overrides),
    ):
        if any(value < 0.0 or value > 1.0 for value in values.values()):
            raise ValueError(f"{name} values must be in [0, 1]")
    if any(value <= 0.0 for value in args.rotation_gate_max_jump_overrides.values()):
        raise ValueError("--rotation-gate-max-jump-overrides values must be positive")
    if any(value < 1 for value in args.rotation_gate_confirm_frames_overrides.values()):
        raise ValueError("--rotation-gate-confirm-frames-overrides values must be >= 1")
    if any(value <= 0.0 for value in args.rotation_gate_confirm_angle_overrides.values()):
        raise ValueError("--rotation-gate-confirm-angle-overrides values must be positive")
    if args.raw_model_output:
        args.disable_extra_priors = True
        args.min_box_size = 0.0
        args.max_dets_per_class = 0
        args.extra_max_input_dets = 1000000
        max_dets_per_object_overrides = {}
    validate_paths(args)

    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise ImportError("pyrealsense2 is not installed in this environment.") from exc

    if args.live:
        pipeline, profile = start_realsense_live_pipeline(
            rs, args.width, args.height, args.fps
        )
        print(
            "Live mode: processing the newest RealSense frame available; "
            "capture frames are dropped while neural inference is busy.",
            flush=True,
        )
        if int(args.frame_step) != 1:
            print(
                "Live mode already drops stale capture frames; --frame-step > 1 "
                "will only reduce the pose update rate.",
                flush=True,
            )
    else:
        pipeline, profile = start_realsense_pipeline(
            rs, args.bag, args.width, args.height, args.fps
        )
        playback = profile.get_device().as_playback()
        playback.set_real_time(False)

    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    color_intr = color_stream.get_intrinsics()
    color_is_rgb = color_stream.format() == rs.format.rgb8
    stream_w = int(color_intr.width)
    stream_h = int(color_intr.height)
    K = np.array([[color_intr.fx, 0.0, color_intr.ppx], [0.0, color_intr.fy, color_intr.ppy], [0.0, 0.0, 1.0]], dtype=np.float32)
    print(f"Color stream: {stream_w}x{stream_h}, fx={color_intr.fx:.3f}, fy={color_intr.fy:.3f}, cx={color_intr.ppx:.3f}, cy={color_intr.ppy:.3f}")
    table_roi_xyxy = resolve_table_roi(args, stream_w, stream_h)
    if table_roi_xyxy is not None:
        print(f"Using table ROI in {args.table_roi_mode!r} mode: {table_roi_xyxy}")

    streams = profile.get_streams()
    has_depth_stream = any(s.stream_type() == rs.stream.depth for s in streams)
    align = rs.align(rs.stream.color) if has_depth_stream else None
    use_depth = args.depth_refine != "off"
    use_fast_depth_refine = args.depth_refine == "fast"
    use_sensor_depth = args.depth_refine == "sensor"
    sensor_depth_obj_ids = None
    if args.sensor_depth_obj_ids is not None:
        sensor_depth_obj_ids = {
            int(value)
            for value in args.sensor_depth_obj_ids.split(",")
            if value.strip()
        }
    stable_support_obj_ids = parse_obj_id_csv(args.stable_support_obj_ids)
    ycbv_table_support_obj_ids = parse_obj_id_csv(
        args.ycbv_table_support_obj_ids
    )
    rotation_gate_obj_ids = parse_obj_id_csv(args.rotation_gate_obj_ids)
    local_pnp_refine_obj_ids = parse_obj_id_csv(args.local_pnp_refine_obj_ids)
    if use_depth and not has_depth_stream:
        source_name = "connected RealSense" if args.live else "rosbag"
        raise RuntimeError(
            f"--depth-refine {args.depth_refine} requires a depth stream in the {source_name}."
        )

    depth_scale_m = None
    if has_depth_stream:
        depth_scale_m = float(profile.get_device().first_depth_sensor().get_depth_scale())
        if not np.isfinite(depth_scale_m) or depth_scale_m <= 0:
            raise RuntimeError(f"Invalid RealSense depth scale: {depth_scale_m}")
        print(f"Depth stream: aligned to color, raw unit={depth_scale_m:.9f} m")
    print(
        f"Pose mode: direct GDRN"
        f"{' + fast depth refinement' if use_fast_depth_refine else ''}"
        f"{' + sensor translation' if use_sensor_depth else ''}",
        flush=True,
    )
    if use_sensor_depth and sensor_depth_obj_ids is not None:
        print(
            "Sensor translation object IDs: "
            + ",".join(str(obj_id) for obj_id in sorted(sensor_depth_obj_ids)),
            flush=True,
        )
    ensure_bag_has_frames(
        pipeline,
        align,
        require_depth=use_depth,
        max_attempts=5,
        timeout_ms=3000,
    )

    yolo_predictor = YoloPredictor(
        exp_name="yolox-x",
        config_file_path=args.yolo_config,
        ckpt_file_path=args.yolo_ckpt,
        fuse=True,
        fp16=False,
    )
    detector_output_threshold = float(args.det_score_thr)
    if args.det_track_score_thr is not None:
        detector_output_threshold = min(
            detector_output_threshold,
            float(args.det_track_score_thr),
        )
    if args.det_score_overrides:
        detector_output_threshold = min(
            detector_output_threshold,
            min(args.det_score_overrides.values()),
        )
    if args.det_track_score_overrides:
        detector_output_threshold = min(
            detector_output_threshold,
            min(args.det_track_score_overrides.values()),
        )
    yolo_predictor.cfg.conf_thr = detector_output_threshold
    yolo_predictor.cfg.nms_thr = float(args.det_nms_thr)

    ycbv_predictor = None
    if not args.new_objects_only:
        ycbv_predictor = GdrnPredictor(
            config_file_path=args.ycbv_gdrn_config,
            ckpt_file_path=args.ycbv_gdrn_ckpt,
            path_to_obj_models=args.ycbv_models_dir,
            objs=YCBV21_OBJS,
            vertex_scale=0.001,
            camera_K=K,
            depth_scale=depth_scale_m if depth_scale_m is not None else 1.0,
            use_depth_refine=use_fast_depth_refine,
            depth_refine_iter=int(args.depth_refine_iterations),
            use_pnp=bool(args.ycbv_use_pnp),
        )

    selected_extra_ids = [int(value) for value in args.extra_obj_ids.split(",") if value.strip()]
    custom_model_obj_ids = [
        int(value) for value in args.custom_model_obj_ids.split(",") if value.strip()
    ]
    custom_model_objs = {
        obj_id: CUSTOM_OBJS[obj_id] for obj_id in custom_model_obj_ids
    }
    custom_pnp_obj_ids = None
    if args.custom_pnp_obj_ids is not None:
        custom_pnp_obj_ids = {
            int(value)
            for value in args.custom_pnp_obj_ids.split(",")
            if value.strip()
        }
    pnp_direct_fallback_obj_ids = None
    if args.pnp_direct_fallback_obj_ids is not None:
        pnp_direct_fallback_obj_ids = parse_obj_id_csv(
            args.pnp_direct_fallback_obj_ids
        )
    custom_model_paths = get_custom_model_paths(args)
    custom_predictor = None
    if selected_extra_ids:
        custom_predictor = GdrnPredictor(
            config_file_path=args.custom_gdrn_config,
            ckpt_file_path=args.custom_gdrn_ckpt,
            path_to_obj_models=args.fruit_models_dir,
            model_paths_by_id=custom_model_paths,
            objs=custom_model_objs,
            vertex_scale=1.0,
            camera_K=K,
            depth_scale=depth_scale_m if depth_scale_m is not None else 1.0,
            use_depth_refine=use_fast_depth_refine,
            depth_refine_iter=int(args.depth_refine_iterations),
            # Selective PnP still needs the network's dense XYZ/mask tensors.
            use_pnp=bool(args.extra_use_pnp or custom_pnp_obj_ids),
        )

    extra_det_priors = {}
    if not args.disable_extra_priors:
        extra_det_priors.update(
            load_extra_detection_priors(
                args.custom_train_root,
                selected_extra_ids,
                image_hw=(stream_h, stream_w),
            )
        )
        if extra_det_priors:
            print("Loaded custom detection priors:")
            for obj_id in selected_extra_ids:
                prior = extra_det_priors.get(obj_id)
                if prior is None:
                    continue
                print(f"  obj_id={obj_id} count={prior['count']}")

    mesh_vertices_cache = {}
    if not args.new_objects_only:
        mesh_vertices_cache.update(build_mesh_vertex_cache(args.ycbv_models_dir, YCBV21_OBJS.keys()))
    mesh_vertices_cache.update(build_mesh_vertex_cache(args.orange_models_dir, [ORANGE_OBJ_ID]))
    extra_ids = [
        obj_id
        for obj_id in selected_extra_ids
        if obj_id != ORANGE_OBJ_ID and obj_id not in FRUIT_OBJ_IDS
    ]
    fruit_ids = [obj_id for obj_id in selected_extra_ids if obj_id in FRUIT_OBJ_IDS]
    if extra_ids:
        mesh_vertices_cache.update(build_mesh_vertex_cache(args.extra_models_dir, extra_ids))
    if fruit_ids:
        mesh_vertices_cache.update(build_mesh_vertex_cache(args.fruit_models_dir, fruit_ids))
    for obj_id, scale in mesh_scale_overrides.items():
        vertices = mesh_vertices_cache.get(int(obj_id))
        if vertices is None:
            raise RuntimeError(
                f"Cannot apply isotropic mesh scale: missing mesh for object {obj_id}"
            )
        mesh_vertices_cache[int(obj_id)] = (
            np.asarray(vertices, dtype=np.float32) * float(scale)
        )
    for obj_id, x_scale in mesh_x_scale_overrides.items():
        vertices = mesh_vertices_cache.get(int(obj_id))
        if vertices is None:
            raise RuntimeError(
                f"Cannot apply mesh X scale: missing mesh for object {obj_id}"
            )
        scaled_vertices = np.asarray(vertices, dtype=np.float32).copy()
        scaled_vertices[:, 0] *= float(x_scale)
        mesh_vertices_cache[int(obj_id)] = scaled_vertices
    stable_pose_cache = build_stable_pose_cache(
        mesh_vertices_cache,
        stable_support_obj_ids,
    )
    if stable_support_obj_ids:
        missing_stable = sorted(stable_support_obj_ids - set(stable_pose_cache))
        if missing_stable:
            raise RuntimeError(
                f"Could not derive stable mesh poses for object IDs: {missing_stable}"
            )
        print(
            "Stable tabletop support prior enabled for object IDs: "
            + ",".join(str(obj_id) for obj_id in sorted(stable_support_obj_ids)),
            flush=True,
        )

    writer = None
    if not args.no_save_video:
        os.makedirs(osp.dirname(args.save_video), exist_ok=True)
        writer = cv2.VideoWriter(
            args.save_video,
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(args.fps),
            (stream_w, stream_h),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open video writer for: {args.save_video}")
    if args.save_frames_dir:
        os.makedirs(args.save_frames_dir, exist_ok=True)

    tracks = []
    next_track_id = 0
    frame_idx = 0
    processed_frames = 0
    inference_steps = 0
    infer_times = []
    filter_totals = empty_filter_stats()
    metrics = empty_tracking_metrics()
    custom_pose_counts = {
        obj_id: {
            "detections": 0,
            "poses": 0,
            "kept": 0,
            "invalid": 0,
            "growth": 0,
            "center": 0,
            "iou": 0,
        }
        for obj_id in selected_extra_ids
    }
    custom_geometry = {
        obj_id: {"scale_ratio": [], "depth": [], "center_offset": []}
        for obj_id in selected_extra_ids
    }
    pose_records = []
    postprocessed_pose_records = []
    detection_records = []
    depth_valid_fractions = []
    depth_frames = 0
    missing_depth_frames = 0
    consecutive_timeouts = 0
    pnp_direct_fallbacks = 0
    table_plane = None
    stable_support_totals = {"eligible": 0, "accepted": 0, "fallback": 0}
    ycbv_table_support_totals = {
        "eligible": 0,
        "kept_pnp": 0,
        "direct_fallback": 0,
        "rejected_gap": 0,
        "rejected_penetration": 0,
        "rejected_center_height": 0,
        "missing_mesh": 0,
    }
    pear_direction_totals = {
        "eligible": 0,
        "corrected": 0,
        "lying_corrected": 0,
        "inverted_upright_corrected": 0,
    }
    rotation_gate_totals = {"eligible": 0, "held": 0, "confirmed": 0}
    local_pnp_refine_totals = {
        "eligible": 0,
        "accepted": 0,
        "rejected_angle": 0,
        "rejected_quality": 0,
    }
    orange_color_rescue_totals = {"apple_candidates": 0, "relabelled": 0}
    detection_pose_hold_totals = {"eligible": 0, "accepted": 0, "rejected": 0}

    try:
        while True:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=3000)
            except RuntimeError as exc:
                if "Frame didn't arrive within" in str(exc):
                    consecutive_timeouts += 1
                    print(
                        f"Frame timeout {consecutive_timeouts}/{int(args.max_frame_timeouts)}",
                        flush=True,
                    )
                    if consecutive_timeouts >= int(args.max_frame_timeouts):
                        break
                    continue
                raise
            consecutive_timeouts = 0
            if align is not None:
                frames = align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame() if has_depth_stream else None
            if not color_frame:
                continue
            if use_depth and not depth_frame:
                missing_depth_frames += 1
                continue

            frame_idx += 1
            if frame_idx <= int(args.start_frame):
                continue
            processed_frames += 1
            if processed_frames % 50 == 0:
                print(f"Processed {processed_frames} frames", flush=True)
            color = np.asanyarray(color_frame.get_data())
            if color_is_rgb:
                color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
            depth_raw = None
            if depth_frame:
                depth_raw = np.asanyarray(depth_frame.get_data())
                depth_frames += 1
                depth_valid_fractions.append(float(np.count_nonzero(depth_raw)) / float(depth_raw.size))
                if (
                    stable_support_obj_ids or ycbv_table_support_obj_ids
                ) and table_plane is None:
                    table_plane = estimate_table_plane_from_depth(
                        depth_raw,
                        depth_scale_m,
                        K,
                        table_roi_xyxy,
                    )
                    if table_plane is not None:
                        print(
                            "Estimated tabletop plane: "
                            f"normal={np.round(table_plane['normal'], 4).tolist()} "
                            f"inliers={table_plane['inliers']} "
                            f"median_residual={1000.0 * table_plane['residual_median']:.2f}mm",
                            flush=True,
                        )
            vis = color.copy()
            raw_display_tracks = []

            if frame_idx % int(args.frame_step) == 0:
                inference_steps += 1
                t0 = time.time()
                if table_roi_xyxy is not None and args.table_roi_mode == "crop":
                    yolo_input = crop_image_for_table_roi(color, table_roi_xyxy)
                else:
                    yolo_input = color
                det_raw = run_yolo_inference(
                    yolo_predictor,
                    yolo_input,
                    class_agnostic_nms=bool(args.det_class_agnostic_nms),
                    keep_single_instance=bool(args.det_keep_single_instance),
                )
                detector_output_threshold = float(args.det_score_thr)
                if args.det_track_score_thr is not None:
                    detector_output_threshold = min(
                        detector_output_threshold,
                        float(args.det_track_score_thr),
                    )
                if args.det_score_overrides:
                    detector_output_threshold = min(
                        detector_output_threshold,
                        min(args.det_score_overrides.values()),
                    )
                if args.det_track_score_overrides:
                    detector_output_threshold = min(
                        detector_output_threshold,
                        min(args.det_track_score_overrides.values()),
                    )
                det_out = filter_yolo_outputs(
                    yolo_predictor,
                    yolo_input,
                    det_raw,
                    score_thr=detector_output_threshold,
                    min_box_size=float(args.min_box_size),
                    max_dets_per_class=int(args.max_dets_per_class),
                    force_rescale=True,
                )
                if table_roi_xyxy is not None:
                    if args.table_roi_mode == "crop":
                        det_out = remap_detections_from_roi(det_out, table_roi_xyxy)
                    else:
                        det_out = filter_detections_by_roi(det_out, table_roi_xyxy)
                det_out, color_rescue_stats = rescue_orange_detections_from_apple(
                    det_out, color, args
                )
                for key, value in color_rescue_stats.items():
                    orange_color_rescue_totals[key] += int(value)
                det_out = apply_detection_hysteresis(det_out, tracks, args)
                det_out = limit_detections_per_object(
                    det_out, max_dets_per_object_overrides
                )
                if det_out and det_out[0] is not None:
                    for detection in det_out[0].detach().cpu().numpy():
                        detection_records.append(
                            {
                                "frame_id": int(frame_idx - 1),
                                "obj_id": int(detection[6]) + 1,
                                "score": float(detection[4] * detection[5]),
                                "bbox_est": np.asarray(
                                    detection[:4], dtype=np.float32
                                ).tolist(),
                            }
                        )
                candidates = []

                ycbv_det = None if ycbv_predictor is None else filter_ycbv21_for_gdrn(det_out)
                if ycbv_det is not None:
                    data = ycbv_predictor.preprocessing(
                        ycbv_det,
                        color,
                        depth_img=depth_raw if use_fast_depth_refine else None,
                    )
                    if data is not None:
                        out = ycbv_predictor.inference(data)
                        ycbv_predictor.postprocessing(data, out)
                        ycbv_results = data.get("cur_res", [])
                        ycbv_direct_alternatives = build_direct_pose_alternatives(
                            ycbv_results,
                            out,
                            set(YCBV21_OBJS) if args.ycbv_use_pnp else set(),
                        )
                        if use_sensor_depth:
                            refine_pose_translations_from_sensor_depth(
                                ycbv_results,
                                depth_raw,
                                depth_scale_m,
                                K,
                                mesh_vertices_cache,
                                allowed_obj_ids=sensor_depth_obj_ids,
                            )
                            refine_pose_translations_from_sensor_depth(
                                list(ycbv_direct_alternatives.values()),
                                depth_raw,
                                depth_scale_m,
                                K,
                                mesh_vertices_cache,
                                allowed_obj_ids=sensor_depth_obj_ids,
                            )
                        ycbv_results, ycbv_support_stats = (
                            apply_ycbv_table_support_filter(
                                ycbv_results,
                                ycbv_direct_alternatives,
                                ycbv_table_support_obj_ids,
                                table_plane,
                                mesh_vertices_cache,
                                max_gap=float(args.ycbv_table_support_max_gap),
                                max_penetration=float(
                                    args.ycbv_table_support_max_penetration
                                ),
                                max_center_height=float(
                                    args.ycbv_table_support_max_center_height
                                ),
                                fallback_to_direct=bool(
                                    args.ycbv_pnp_fallback_to_direct
                                ),
                            )
                        )
                        for key, value in ycbv_support_stats.items():
                            ycbv_table_support_totals[key] += int(value)
                        data["cur_res"] = ycbv_results
                        pose_records.extend(
                            pose_result_record(frame_idx, "ycbv21", res)
                            for res in ycbv_results
                        )
                        if args.raw_model_output:
                            filtered = keep_bad_extra_pose(
                                ycbv_results,
                                mesh_vertices_cache,
                                K,
                            )
                            stats = empty_filter_stats()
                            stats["num_pose_candidates"] = len(ycbv_results)
                            stats["num_pose_kept"] = len(filtered)
                        else:
                            filtered, stats = filter_pose_results(
                                ycbv_results,
                                mesh_vertices_cache,
                                K,
                                max_growth=float(args.max_pose_box_growth),
                                max_center_offset=float(args.max_pose_center_offset),
                                min_iou=float(args.min_pose_bbox_iou),
                            )
                        add_stats(filter_totals, stats)
                        for res in filtered:
                            cand = detection_to_candidate(res, ycbv_predictor, mesh_vertices_cache, K)
                            if cand is not None:
                                candidates.append(cand)

                custom_det = filter_custom_classaware_for_gdrn(
                    det_out,
                    selected_extra_ids,
                    custom_model_obj_ids,
                    tracks=tracks,
                    priors=extra_det_priors,
                    image_hw=(stream_h, stream_w),
                    args=args,
                )
                if custom_det is not None:
                    for local_cls in custom_det[0][:, 6].detach().cpu().to(torch.long).tolist():
                        obj_id = custom_model_obj_ids[int(local_cls)]
                        if obj_id in custom_pose_counts:
                            custom_pose_counts[obj_id]["detections"] += 1
                    data = custom_predictor.preprocessing(
                        custom_det,
                        color,
                        depth_img=depth_raw if use_fast_depth_refine else None,
                    )
                    if data is not None:
                        out = custom_predictor.inference(data)
                        custom_predictor.postprocessing(
                            data,
                            out,
                            pnp_obj_ids=custom_pnp_obj_ids,
                        )
                        custom_res = data.get("cur_res", [])
                        direct_alternatives = build_direct_pose_alternatives(
                            custom_res,
                            out,
                            custom_pnp_obj_ids,
                        )
                        if use_sensor_depth:
                            refine_pose_translations_from_sensor_depth(
                                custom_res,
                                depth_raw,
                                depth_scale_m,
                                K,
                                mesh_vertices_cache,
                                allowed_obj_ids=sensor_depth_obj_ids,
                            )
                            if direct_alternatives:
                                refine_pose_translations_from_sensor_depth(
                                    list(direct_alternatives.values()),
                                    depth_raw,
                                    depth_scale_m,
                                    K,
                                    mesh_vertices_cache,
                                    allowed_obj_ids=sensor_depth_obj_ids,
                                )
                        if args.pnp_fallback_to_direct:
                            pnp_direct_fallbacks += apply_pnp_direct_fallback(
                                custom_res,
                                direct_alternatives,
                                mesh_vertices_cache,
                                K,
                                allowed_obj_ids=pnp_direct_fallback_obj_ids,
                            )
                        local_refine_stats = refine_direct_poses_local_pnp(
                            custom_res,
                            data,
                            out,
                            custom_predictor,
                            local_pnp_refine_obj_ids,
                            max_angle_deg=float(args.local_pnp_refine_max_angle_deg),
                            min_improvement=float(args.local_pnp_refine_min_improvement),
                            max_points=int(args.local_pnp_refine_max_points),
                        )
                        for key, value in local_refine_stats.items():
                            local_pnp_refine_totals[key] += int(value)
                        support_stats = apply_stable_support_prior(
                            custom_res,
                            stable_support_obj_ids,
                            stable_pose_cache,
                            table_plane,
                            mesh_vertices_cache,
                            K,
                            tracks=tracks,
                            track_min_iou=float(args.track_min_iou),
                            track_max_center_dist=float(args.track_max_center_dist),
                            max_center_height=float(
                                args.stable_support_max_center_height
                            ),
                            max_translation_shift=float(
                                args.stable_support_max_translation_shift
                            ),
                            max_quality_drop=float(
                                args.stable_support_max_quality_drop
                            ),
                            temporal_weight=float(
                                args.stable_support_temporal_weight
                            ),
                            max_rotation_jump_deg=float(
                                args.stable_support_max_rotation_jump_deg
                            ),
                            temporal_weight_overrides=(
                                stable_temporal_weight_overrides
                            ),
                            max_rotation_jump_overrides=(
                                stable_max_rotation_jump_overrides
                            ),
                        )
                        for key, value in support_stats.items():
                            stable_support_totals[key] += int(value)
                        if not args.disable_pear_lying_direction_correction:
                            pear_direction_stats = correct_lying_pear_direction(
                                custom_res,
                                table_plane,
                                args.pear_lying_max_upright_cos,
                            )
                            for key, value in pear_direction_stats.items():
                                pear_direction_totals[key] += int(value)
                        apply_local_z_pose_flips(
                            custom_res, local_z_flip_obj_ids
                        )
                        pose_records.extend(
                            pose_result_record(frame_idx, "custom12", res)
                            for res in custom_res
                        )
                        for res in custom_res:
                            obj_id = int(res["obj_id"])
                            if obj_id in custom_pose_counts:
                                custom_pose_counts[obj_id]["poses"] += 1
                            vertices = mesh_vertices_cache.get(obj_id)
                            if vertices is None or obj_id not in custom_geometry:
                                continue
                            points_2d = project_pose_points(
                                K=K,
                                R=res["R"],
                                t=res["t"],
                                vertices=vertices,
                            )
                            pose_bbox = compute_points_bbox(points_2d)
                            if pose_bbox is None:
                                continue
                            det_bbox = np.asarray(res["bbox_est"], dtype=np.float32)
                            det_w = max(float(det_bbox[2] - det_bbox[0]), 1.0)
                            det_h = max(float(det_bbox[3] - det_bbox[1]), 1.0)
                            pose_w = max(float(pose_bbox[2] - pose_bbox[0]), 1.0)
                            pose_h = max(float(pose_bbox[3] - pose_bbox[1]), 1.0)
                            det_diag = max(float(np.hypot(det_w, det_h)), 1.0)
                            center_offset = float(
                                np.linalg.norm(
                                    0.5 * (pose_bbox[:2] + pose_bbox[2:])
                                    - 0.5 * (det_bbox[:2] + det_bbox[2:])
                                )
                                / det_diag
                            )
                            custom_geometry[obj_id]["scale_ratio"].append(
                                max(pose_w / det_w, pose_h / det_h)
                            )
                            custom_geometry[obj_id]["depth"].append(
                                float(np.asarray(res["t"]).reshape(3)[2])
                            )
                            custom_geometry[obj_id]["center_offset"].append(center_offset)
                        if args.raw_model_output or args.keep_bad_extra_pose:
                            filtered = keep_bad_extra_pose(custom_res, mesh_vertices_cache, K)
                            stats = empty_filter_stats()
                            stats["num_pose_candidates"] = len(custom_res)
                            stats["num_pose_kept"] = len(filtered)
                        else:
                            custom_growth = float(
                                args.extra_max_pose_box_growth
                                if args.extra_max_pose_box_growth is not None
                                else args.max_pose_box_growth
                            )
                            custom_center = float(
                                args.extra_max_pose_center_offset
                                if args.extra_max_pose_center_offset is not None
                                else args.max_pose_center_offset
                            )
                            custom_iou = float(
                                args.extra_min_pose_bbox_iou
                                if args.extra_min_pose_bbox_iou is not None
                                else args.min_pose_bbox_iou
                            )
                            filtered = []
                            stats = empty_filter_stats()
                            for res in custom_res:
                                obj_id = int(res["obj_id"])
                                object_filtered, obj_stats = filter_pose_results(
                                    [res],
                                    mesh_vertices_cache,
                                    K,
                                    max_growth=float(
                                        pose_growth_overrides.get(
                                            obj_id, custom_growth
                                        )
                                    ),
                                    max_center_offset=custom_center,
                                    min_iou=custom_iou,
                                )
                                filtered.extend(object_filtered)
                                add_stats(stats, obj_stats)
                                if obj_id not in custom_pose_counts:
                                    continue
                                custom_pose_counts[obj_id]["invalid"] += (
                                    obj_stats["rejected_missing_mesh"]
                                    + obj_stats["rejected_invalid_projection"]
                                )
                                custom_pose_counts[obj_id]["growth"] += obj_stats["rejected_growth"]
                                custom_pose_counts[obj_id]["center"] += obj_stats["rejected_center"]
                                custom_pose_counts[obj_id]["iou"] += obj_stats["rejected_iou"]
                        add_stats(filter_totals, stats)
                        for res in filtered:
                            obj_id = int(res["obj_id"])
                            if obj_id in custom_pose_counts:
                                custom_pose_counts[obj_id]["kept"] += 1
                            cand = detection_to_candidate(
                                res,
                                custom_predictor,
                                mesh_vertices_cache,
                                K,
                            )
                            if cand is not None:
                                candidates.append(cand)

                if not args.raw_model_output:
                    hold_stats = add_detection_supported_pose_holds(
                        candidates=candidates,
                        tracks=tracks,
                        det_out=det_out,
                        obj_ids=detection_pose_hold_obj_ids,
                        predictor=custom_predictor,
                        mesh_vertices_cache=mesh_vertices_cache,
                        depth_raw=depth_raw,
                        depth_scale_m=depth_scale_m,
                        camera_K=K,
                        pose_growth_overrides=pose_growth_overrides,
                        default_growth=float(
                            args.extra_max_pose_box_growth
                            if args.extra_max_pose_box_growth is not None
                            else args.max_pose_box_growth
                        ),
                        max_center_offset=float(
                            args.extra_max_pose_center_offset
                            if args.extra_max_pose_center_offset is not None
                            else args.max_pose_center_offset
                        ),
                        min_iou=float(
                            args.extra_min_pose_bbox_iou
                            if args.extra_min_pose_bbox_iou is not None
                            else args.min_pose_bbox_iou
                        ),
                        args=args,
                    )
                    for key, value in hold_stats.items():
                        detection_pose_hold_totals[key] += int(value)

                if args.raw_model_output:
                    raw_display_tracks = [
                        initialize_track(candidate, track_id)
                        for track_id, candidate in enumerate(candidates)
                    ]
                    tracks = []
                else:
                    rotation_gate_stats = apply_candidate_rotation_gate(
                        candidates,
                        tracks,
                        rotation_gate_obj_ids,
                        args,
                    )
                    for key, value in rotation_gate_stats.items():
                        rotation_gate_totals[key] += int(value)
                    tracks, next_track_id = update_tracks(
                        tracks=tracks,
                        candidates=candidates,
                        next_track_id=next_track_id,
                        args=args,
                        metrics=metrics,
                    )
                infer_times.append(time.time() - t0)
                if len(infer_times) > 100:
                    infer_times.pop(0)
            else:
                for track in tracks:
                    track["missed"] += 1
                    track["age"] += 1
                tracks = [track for track in tracks if track["missed"] <= int(args.track_max_missed)]

            if args.raw_model_output:
                display_tracks = raw_display_tracks
            else:
                display_tracks = get_display_tracks_with_overrides(
                    tracks,
                    int(args.track_hold_frames),
                    int(args.track_min_hits),
                    track_hold_overrides,
                )
            for track in display_tracks:
                postprocessed_pose_records.append(
                    {
                        "frame_id": int(frame_idx - 1),
                        "obj_id": int(track["obj_id"]),
                        "score": float(track.get("score", 1.0)),
                        "bbox_est": np.asarray(
                            track["bbox"], dtype=np.float32
                        ).reshape(4).tolist(),
                        "R": np.asarray(
                            track["smooth_R"], dtype=np.float32
                        ).reshape(3, 3).tolist(),
                        "t": np.asarray(
                            track["smooth_t"], dtype=np.float32
                        ).reshape(3).tolist(),
                        "track_id": int(track["track_id"]),
                        "hits": int(track["hits"]),
                        "missed": int(track["missed"]),
                    }
                )
                color_hull = (255, 0, 0)
                obj_id = int(track["obj_id"])
                if obj_id == ORANGE_OBJ_ID:
                    color_hull = (0, 140, 255)
                elif obj_id == 23:
                    color_hull = (255, 255, 0)
                elif obj_id == 24:
                    color_hull = (255, 0, 255)
                elif obj_id == 25:
                    color_hull = (0, 255, 255)
                elif obj_id == 26:
                    color_hull = (0, 200, 120)
                elif obj_id == 27:
                    color_hull = (0, 0, 255)
                elif obj_id == 28:
                    color_hull = (0, 255, 255)
                elif obj_id == 29:
                    color_hull = (180, 0, 255)
                elif obj_id == 30:
                    color_hull = (0, 255, 0)
                elif obj_id == 31:
                    color_hull = (80, 170, 255)
                elif obj_id == 32:
                    color_hull = (180, 80, 180)
                elif obj_id == 33:
                    color_hull = (230, 230, 230)
                draw_hull_with_thickness(vis, K, track, color_hull, int(args.hull_thickness))
                if args.draw_pose_axes:
                    draw_pose_axes(
                        vis,
                        K,
                        track,
                        length_scale=float(args.pose_axis_length_scale),
                        thickness=int(args.pose_axis_thickness),
                    )

            if (args.show_performance or args.live) and infer_times:
                mean_seconds = float(np.mean(infer_times))
                performance_text = (
                    f"pose {1.0 / mean_seconds:.2f} FPS | "
                    f"{1000.0 * mean_seconds:.0f} ms | latest frame"
                )
                cv2.putText(
                    vis,
                    performance_text,
                    (16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (255, 255, 255),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    vis,
                    performance_text,
                    (16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (20, 20, 20),
                    1,
                    cv2.LINE_AA,
                )
            if writer is not None:
                writer.write(vis)
            if args.save_frames_dir:
                cv2.imwrite(osp.join(args.save_frames_dir, f"frame_{frame_idx:06d}.jpg"), vis)
            if not args.no_display:
                cv2.imshow("smoothed_pose_hulls", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if int(args.max_frames) > 0 and processed_frames >= int(args.max_frames):
                break
    except KeyboardInterrupt:
        print("Inference stopped by operator.", flush=True)
    finally:
        if writer is not None:
            writer.release()
        pipeline.stop()
        if not args.no_display:
            cv2.destroyAllWindows()

    if writer is not None:
        print(f"Saved video: {args.save_video}")
    print(f"Processed frames: {processed_frames}")
    print(f"Inference steps: {inference_steps}")
    print(
        f"Depth frames: {depth_frames}, missing required depth frames: {missing_depth_frames}"
    )
    if infer_times:
        print(f"Average inference time: {1000.0 * float(np.mean(infer_times)):.1f} ms")
    print("Pose filter summary:")
    for key in sorted(filter_totals):
        print(f"  {key}: {filter_totals[key]}")
    print("Tracking summary:")
    for key in ("created_tracks", "dropped_tracks", "matched_updates", "mug_symmetry_corrections"):
        print(f"  {key}: {metrics[key]}")
    print(f"PnP -> direct GDRN fallbacks: {pnp_direct_fallbacks}")
    if local_pnp_refine_obj_ids:
        print(
            "Bounded local XYZ refinement: "
            + " ".join(
                f"{key}={value}" for key, value in local_pnp_refine_totals.items()
            )
        )
    if stable_support_obj_ids:
        print(
            "Stable support prior: "
            f"eligible={stable_support_totals['eligible']} "
            f"accepted={stable_support_totals['accepted']} "
            f"fallback={stable_support_totals['fallback']}"
        )
    if ycbv_table_support_obj_ids:
        print(
            "YCBV table support: "
            + " ".join(
                f"{key}={value}"
                for key, value in ycbv_table_support_totals.items()
            )
        )
    if not args.disable_pear_lying_direction_correction:
        print(
            "Pear direction correction: "
            f"eligible={pear_direction_totals['eligible']} "
            f"corrected={pear_direction_totals['corrected']} "
            f"lying={pear_direction_totals['lying_corrected']} "
            "inverted_upright="
            f"{pear_direction_totals['inverted_upright_corrected']}"
        )
    print("Custom per-object summary:")
    for obj_id in selected_extra_ids:
        counts = custom_pose_counts[obj_id]
        geometry = custom_geometry[obj_id]
        if geometry["scale_ratio"]:
            scale_median = float(np.median(geometry["scale_ratio"]))
            depth_median = float(np.median(geometry["depth"]))
            center_median = float(np.median(geometry["center_offset"]))
            geometry_text = (
                f" median_scale={scale_median:.2f}x"
                f" median_z={depth_median:.3f}m"
                f" median_center_offset={center_median:.2f}"
            )
        else:
            geometry_text = ""
        print(
            f"  {obj_id}:{CUSTOM_OBJS[obj_id]} "
            f"detections={counts['detections']} poses={counts['poses']} kept={counts['kept']} "
            f"rejected(invalid={counts['invalid']}, growth={counts['growth']}, "
            f"center={counts['center']}, iou={counts['iou']}){geometry_text}"
        )

    if args.save_results_json:
        results_dir = osp.dirname(osp.abspath(args.save_results_json))
        os.makedirs(results_dir, exist_ok=True)
        custom_summary = {}
        for obj_id in selected_extra_ids:
            custom_summary[str(obj_id)] = {
                "name": CUSTOM_OBJS[obj_id],
                **custom_pose_counts[obj_id],
                "scale_ratio": finite_distribution_summary(custom_geometry[obj_id]["scale_ratio"]),
                "z_m": finite_distribution_summary(custom_geometry[obj_id]["depth"]),
                "center_offset": finite_distribution_summary(custom_geometry[obj_id]["center_offset"]),
            }
        payload = {
            "metadata": {
                "source": "live_realsense" if args.live else osp.abspath(args.bag),
                "pose_mode": {
                    "off": "direct",
                    "fast": "direct_fast_depth",
                    "sensor": "direct_sensor_translation",
                }[args.depth_refine],
                "depth_refine_iterations": int(args.depth_refine_iterations),
                "sensor_depth_obj_ids": (
                    sorted(sensor_depth_obj_ids)
                    if sensor_depth_obj_ids is not None
                    else None
                ),
                "depth_scale_m": depth_scale_m,
                "det_score_threshold": float(args.det_score_thr),
                "det_score_overrides": {
                    str(obj_id): float(value)
                    for obj_id, value in sorted(args.det_score_overrides.items())
                },
                "det_track_score_threshold": (
                    float(args.det_track_score_thr)
                    if args.det_track_score_thr is not None
                    else float(args.det_score_thr)
                ),
                "det_track_score_overrides": {
                    str(obj_id): float(value)
                    for obj_id, value in sorted(
                        args.det_track_score_overrides.items()
                    )
                },
                "class_hysteresis_groups": [
                    sorted(group)
                    for group in parse_class_hysteresis_groups(
                        args.class_hysteresis_groups
                    )
                ],
                "class_switch_confirm_frames": int(
                    args.class_switch_confirm_frames
                ),
                "class_lock_min_hits": int(args.class_lock_min_hits),
                "orange_apple_color_rescue": {
                    "enabled": bool(args.orange_apple_color_rescue),
                    "min_orange_fraction": float(args.orange_color_min_fraction),
                    "max_green_fraction": float(
                        args.orange_color_max_green_fraction
                    ),
                    **orange_color_rescue_totals,
                },
                "pose_growth_overrides": {
                    str(obj_id): float(value)
                    for obj_id, value in sorted(pose_growth_overrides.items())
                },
                "max_dets_per_object_overrides": {
                    str(obj_id): int(value)
                    for obj_id, value in sorted(
                        max_dets_per_object_overrides.items()
                    )
                },
                "track_hold_overrides": {
                    str(obj_id): int(value)
                    for obj_id, value in sorted(track_hold_overrides.items())
                },
                "detection_pose_hold_obj_ids": sorted(
                    detection_pose_hold_obj_ids
                ),
                "detection_pose_hold": detection_pose_hold_totals,
                "local_z_flip_obj_ids": sorted(local_z_flip_obj_ids),
                "pose_axes": {
                    "enabled": bool(args.draw_pose_axes),
                    "length_scale": float(args.pose_axis_length_scale),
                    "thickness": int(args.pose_axis_thickness),
                },
                "mesh_x_scale_overrides": {
                    str(obj_id): float(value)
                    for obj_id, value in sorted(mesh_x_scale_overrides.items())
                },
                "mesh_scale_overrides": {
                    str(obj_id): float(value)
                    for obj_id, value in sorted(mesh_scale_overrides.items())
                },
                "translation_ema_overrides": {
                    str(obj_id): float(value)
                    for obj_id, value in sorted(
                        args.translation_ema_overrides.items()
                    )
                },
                "rotation_slerp_overrides": {
                    str(obj_id): float(value)
                    for obj_id, value in sorted(
                        args.rotation_slerp_overrides.items()
                    )
                },
                "stable_support_temporal_weight_overrides": {
                    str(obj_id): float(value)
                    for obj_id, value in sorted(
                        stable_temporal_weight_overrides.items()
                    )
                },
                "stable_support_max_rotation_jump_overrides": {
                    str(obj_id): float(value)
                    for obj_id, value in sorted(
                        stable_max_rotation_jump_overrides.items()
                    )
                },
                "raw_model_output": bool(args.raw_model_output),
                "ycbv_use_pnp": bool(args.ycbv_use_pnp),
                "ycbv_pnp_fallback_to_direct": bool(
                    args.ycbv_pnp_fallback_to_direct
                ),
                "ycbv_table_support_obj_ids": sorted(
                    ycbv_table_support_obj_ids
                ),
                "ycbv_table_support_max_gap_m": float(
                    args.ycbv_table_support_max_gap
                ),
                "ycbv_table_support_max_penetration_m": float(
                    args.ycbv_table_support_max_penetration
                ),
                "ycbv_table_support_max_center_height_m": float(
                    args.ycbv_table_support_max_center_height
                ),
                "ycbv_table_support": ycbv_table_support_totals,
                "custom_model_obj_ids": custom_model_obj_ids,
                "selected_extra_obj_ids": selected_extra_ids,
                "custom_use_pnp": bool(args.extra_use_pnp),
                "custom_pnp_obj_ids": (
                    sorted(custom_pnp_obj_ids)
                    if custom_pnp_obj_ids is not None
                    else None
                ),
                "pnp_fallback_to_direct": bool(args.pnp_fallback_to_direct),
                "pnp_direct_fallback_obj_ids": (
                    sorted(pnp_direct_fallback_obj_ids)
                    if pnp_direct_fallback_obj_ids is not None
                    else None
                ),
                "pnp_direct_fallbacks": int(pnp_direct_fallbacks),
                "stable_support_obj_ids": sorted(stable_support_obj_ids),
                "stable_support": stable_support_totals,
                "pear_lying_direction_correction": {
                    "enabled": not bool(
                        args.disable_pear_lying_direction_correction
                    ),
                    "max_upright_cos": float(args.pear_lying_max_upright_cos),
                    **pear_direction_totals,
                },
                "rotation_gate_obj_ids": sorted(rotation_gate_obj_ids),
                "local_pnp_refine_obj_ids": sorted(local_pnp_refine_obj_ids),
                "local_pnp_refine_max_angle_deg": float(
                    args.local_pnp_refine_max_angle_deg
                ),
                "local_pnp_refine_min_improvement": float(
                    args.local_pnp_refine_min_improvement
                ),
                "local_pnp_refine_max_points": int(args.local_pnp_refine_max_points),
                "local_pnp_refinement": local_pnp_refine_totals,
                "rotation_gate_max_jump_overrides": {
                    str(obj_id): float(value)
                    for obj_id, value in sorted(
                        args.rotation_gate_max_jump_overrides.items()
                    )
                },
                "rotation_gate_confirm_frames_overrides": {
                    str(obj_id): int(value)
                    for obj_id, value in sorted(
                        args.rotation_gate_confirm_frames_overrides.items()
                    )
                },
                "rotation_gate_confirm_angle_overrides": {
                    str(obj_id): float(value)
                    for obj_id, value in sorted(
                        args.rotation_gate_confirm_angle_overrides.items()
                    )
                },
                "rotation_gate": rotation_gate_totals,
                "table_plane": (
                    {
                        "normal": table_plane["normal"].tolist(),
                        "offset": float(table_plane["offset"]),
                        "inliers": int(table_plane["inliers"]),
                        "residual_median": float(
                            table_plane["residual_median"]
                        ),
                    }
                    if table_plane is not None
                    else None
                ),
                "yolo_config": osp.abspath(args.yolo_config),
                "yolo_checkpoint": osp.abspath(args.yolo_ckpt),
                "ycbv_gdrn_config": osp.abspath(args.ycbv_gdrn_config),
                "ycbv_gdrn_checkpoint": osp.abspath(args.ycbv_gdrn_ckpt),
                "custom_gdrn_config": osp.abspath(args.custom_gdrn_config),
                "custom_gdrn_checkpoint": osp.abspath(args.custom_gdrn_ckpt),
                "frame_step": int(args.frame_step),
                "start_frame": int(args.start_frame),
                "max_frames": int(args.max_frames),
                "processed_frames": int(processed_frames),
                "inference_steps": int(inference_steps),
                "camera_K": K.tolist(),
            },
            "depth": {
                "frames": int(depth_frames),
                "missing_required_frames": int(missing_depth_frames),
                "valid_fraction": finite_distribution_summary(depth_valid_fractions),
            },
            "pose_filter": filter_totals,
            "tracking": metrics,
            "custom_objects": custom_summary,
            "detections": detection_records,
            "poses": pose_records,
            "postprocessed_poses": postprocessed_pose_records,
        }
        with open(args.save_results_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved pose results: {args.save_results_json}")


if __name__ == "__main__":
    main()
