_base_ = ["./new_objects_12_author30k_old20_balancedval_scratch40e_bs32_stable.py"]

# Controlled scratch comparison against the completed 50k-corpus run.
# The corpus contains 80k unique images: 75k train and the unchanged 5k
# holdout. The first author-like 30k render is combined with a class-balanced
# 30k target-close render focused exclusively on objects 22-33.
OUTPUT_DIR = (
    "output/gdrn/ycbvNewPbr/"
    "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
    "new_objects_12_author60k_old20_balancedval_scratch40e_bs32_pose_safe_v2"
)

DATASETS = dict(
    TRAIN=(
        "ycbv_new_12_author_authors_randomized_30000_train30k",
        "ycbv_new_12_author_targetclose_30000_train30k",
        "ycbv_new_12_author30k_old20_train15k",
    ),
    TEST=("ycbv_new_12_author30k_old20_val5k_balanced",),
    DET_FILES_TEST=(),
    SYM_OBJS=["033_golf_ball"],
)

SOLVER = dict(
    IMS_PER_BATCH=32,
    REFERENCE_BS=32,
    TOTAL_EPOCHS=40,
    CHECKPOINT_PERIOD=1,
    CHECKPOINT_BY_EPOCH=True,
    MAX_TO_KEEP=10,
    OPTIMIZER_CFG=dict(_delete_=True, type="Ranger", lr=2e-4, weight_decay=0.01),
    WARMUP_ITERS=1000,
    ANNEAL_POINT=0.72,
    CLIP_GRADIENTS=dict(
        ENABLED=True,
        CLIP_TYPE="full_model",
        CLIP_VALUE=1.0,
        NORM_TYPE=2.0,
    ),
    SET_NAN_GRAD_TO_ZERO=True,
    AMP=dict(ENABLED=False),
)

MODEL = dict(
    WEIGHTS="",
    POSE_NET=dict(
        NUM_CLASSES=12,
        XYZ_ONLINE=False,
        BACKBONE=dict(INIT_CFG=dict(pretrained=True)),
    ),
)

TEST = dict(
    EVAL_PERIOD=0,
    VIS=False,
    TEST_BBOX_TYPE="gt",
    USE_PNP=False,
)

VAL = dict(
    DATASET_NAME="ycbv33_author60k_old20_balanced",
    SPLIT="train_pbr",
    SPLIT_TYPE="val5k_50author_50lab",
    ERROR_TYPES="vsd,mspd,mssd",
    USE_BOP=True,
    SAVE_BOP_CSV_ONLY=True,
    N_TOP=1,
)
