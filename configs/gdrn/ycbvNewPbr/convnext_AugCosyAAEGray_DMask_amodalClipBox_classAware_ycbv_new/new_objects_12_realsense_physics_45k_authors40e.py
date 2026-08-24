_base_ = ["./new_objects_12_authors40e.py"]

# Train on scenes 000000-000044 (30k general + 15k lab-specific). Scenes
# 000045-000049 are held out as a 5k lab-specific validation set.
OUTPUT_DIR = (
    "output/gdrn/ycbvNewPbr/"
    "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
    "new_objects_12_realsense_physics_45k_authors40e"
)

DATASETS = dict(
    TRAIN=("ycbv_new_12_realsense_physics_50000_train45k",),
    TEST=("ycbv_new_12_realsense_physics_50000_val5k",),
    DET_FILES_TEST=(),
    SYM_OBJS=["033_golf_ball"],
)

TEST = dict(
    EVAL_PERIOD=0,
    VIS=False,
    TEST_BBOX_TYPE="gt",
    USE_PNP=False,
)

# Preserve every 5-epoch checkpoint for held-out checkpoint selection. Nine
# slots cover epochs 5..40 plus the final save without deleting early models.
SOLVER = dict(
    MAX_TO_KEEP=9,
)

# Eval-only writes standard BOP CSV predictions. The separate evaluator in
# tools/object_pipeline calculates MSSD, MSPD and VSD against the held-out GT.
VAL = dict(
    DATASET_NAME="ycbv33_realsense_physics_50000",
    SPLIT="train_pbr",
    SPLIT_TYPE="val5k",
    ERROR_TYPES="vsd,mspd,mssd",
    USE_BOP=True,
    SAVE_BOP_CSV_ONLY=True,
    N_TOP=1,
)
