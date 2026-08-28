_base_ = ["./new_objects_12_authors40e.py"]

# Diagnostic only: the network must memorize these four images before a 40-epoch
# run is allowed. Augmentation and train/test crop differences are disabled.
OUTPUT_DIR = (
    "output/gdrn/ycbvNewPbr/"
    "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
    "new_objects_12_hybrid_overfit_gate"
)

INPUT = dict(
    CHANGE_BG_PROB=0.0,
    COLOR_AUG_PROB=0.0,
    TRUNCATE_FG=False,
    DZI_TYPE="none",
    DZI_PAD_SCALE=1.0,
    DZI_SCALE_RATIO=0.0,
    DZI_SHIFT_RATIO=0.0,
)

DATASETS = dict(
    TRAIN=("ycbv_new_12_hybrid_posecheck4_overfit",),
    TEST=("ycbv_new_12_hybrid_posecheck4_overfit",),
    DET_FILES_TEST=(),
    SYM_OBJS=["033_golf_ball"],
)

DATALOADER = dict(
    NUM_WORKERS=0,
    FILTER_VISIB_THR=0.0,
)

SOLVER = dict(
    IMS_PER_BATCH=4,
    REFERENCE_BS=4,
    TOTAL_EPOCHS=50,
    WARMUP_ITERS=20,
    CHECKPOINT_PERIOD=10,
    CHECKPOINT_BY_EPOCH=True,
    MAX_TO_KEEP=6,
)

MODEL = dict(
    BBOX_TYPE="VISIB",
    POSE_NET=dict(
        NUM_CLASSES=12,
        XYZ_ONLINE=False,
    ),
)

TEST = dict(
    EVAL_PERIOD=10,
    VIS=False,
    TEST_BBOX_TYPE="gt",
    USE_PNP=False,
)

VAL = dict(
    DATASET_NAME="ycbv33_hybrid_lab_posecheck_4",
    SPLIT="train_pbr",
    SPLIT_TYPE="overfit4",
    ERROR_TYPES="vsd,mspd,mssd",
    USE_BOP=True,
    SAVE_BOP_CSV_ONLY=True,
    N_TOP=1,
)
