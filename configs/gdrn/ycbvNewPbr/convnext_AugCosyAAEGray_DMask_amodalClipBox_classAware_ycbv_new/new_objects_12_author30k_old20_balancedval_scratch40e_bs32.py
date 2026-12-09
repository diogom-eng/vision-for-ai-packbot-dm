_base_ = ["./new_objects_12_authors40e.py"]

# Scratch pose run over the replacement 50k corpus:
# - train: 30k freshly rendered author-like + 15k retained old-domain images
# - validation: 2.5k author-like + 2.5k lab images
# No prior GDRN checkpoint is loaded. The standard ImageNet ConvNeXt
# initialization remains enabled, matching the authors' training recipe.
OUTPUT_DIR = (
    "/media/diogo_martins/gdrnpp_data/archive_outputs/gdrn/ycbvNewPbr/"
    "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
    "new_objects_12_author30k_old20_balancedval_scratch40e_bs32"
)

DATASETS = dict(
    TRAIN=(
        "ycbv_new_12_author_authors_randomized_30000_train30k",
        "ycbv_new_12_author30k_old20_train15k",
    ),
    TEST=("ycbv_new_12_author30k_old20_val5k_balanced",),
    DET_FILES_TEST=(),
    SYM_OBJS=["033_golf_ball"],
)

DATALOADER = dict(
    NUM_WORKERS=4,
    FILTER_VISIB_THR=0.3,
)

SOLVER = dict(
    IMS_PER_BATCH=32,
    REFERENCE_BS=32,
    TOTAL_EPOCHS=40,
    CHECKPOINT_PERIOD=5,
    CHECKPOINT_BY_EPOCH=True,
    MAX_TO_KEEP=9,
    OPTIMIZER_CFG=dict(_delete_=True, type="Ranger", lr=8e-4, weight_decay=0.01),
    WARMUP_ITERS=1000,
    ANNEAL_POINT=0.72,
    # FP16 can underflow the epsilon used by the 6D rotation normalization
    # during scratch initialization and produce a NaN point-matching loss.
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
    DATASET_NAME="ycbv33_author30k_old20_balanced",
    SPLIT="train_pbr",
    SPLIT_TYPE="val5k_50author_50lab",
    ERROR_TYPES="vsd,mspd,mssd",
    USE_BOP=True,
    SAVE_BOP_CSV_ONLY=True,
    N_TOP=1,
)
