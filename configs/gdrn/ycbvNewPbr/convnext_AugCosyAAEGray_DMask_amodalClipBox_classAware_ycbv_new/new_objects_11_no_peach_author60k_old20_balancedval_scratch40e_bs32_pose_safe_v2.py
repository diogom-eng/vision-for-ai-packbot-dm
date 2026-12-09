_base_ = ["./new_objects_12_author60k_old20_balancedval_scratch40e_bs32_pose_safe_v2.py"]

# Controlled 80k comparison against the completed 50k-corpus run:
# 75k unique training images and the unchanged 5k balanced holdout. Object 31
# remains visible as a distractor, but is not loaded as a pose-training target.
OUTPUT_DIR = (
    "output/gdrn/ycbvNewPbr/"
    "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
    "new_objects_11_no_peach_author60k_old20_balancedval_scratch40e_bs32_pose_safe_v2"
)

DATASETS = dict(
    TRAIN=(
        "ycbv_new_11_no_peach_author_authors_randomized_30000_train30k",
        "ycbv_new_11_no_peach_author_pilemix70_newfocus_30000_train30k",
        "ycbv_new_11_no_peach_author30k_old20_train15k",
    ),
    TEST=("ycbv_new_11_no_peach_author30k_old20_val5k_balanced",),
    DET_FILES_TEST=(),
    SYM_OBJS=["033_golf_ball"],
)

# More host-side concurrency and pinned transfer buffers improve feeding of the
# GPU without changing the batch, gradients, schedule, or numerical precision.
DATALOADER = dict(
    NUM_WORKERS=8,
    PERSISTENT_WORKERS=True,
    PIN_MEMORY=True,
)

MODEL = dict(
    WEIGHTS="",
    POSE_NET=dict(
        NUM_CLASSES=11,
        XYZ_ONLINE=False,
        BACKBONE=dict(INIT_CFG=dict(pretrained=True)),
    ),
)

VAL = dict(
    DATASET_NAME="ycbv33_author60k_old20_no_peach_balanced",
    SPLIT="train_pbr",
    SPLIT_TYPE="val5k_50author_50lab",
    ERROR_TYPES="vsd,mspd,mssd",
    USE_BOP=True,
    SAVE_BOP_CSV_ONLY=True,
    N_TOP=1,
)
