_base_ = ["./new_objects_11_no_peach_author60k_old20_balancedval_scratch40e_bs32_pose_safe_v2.py"]

# 115k train + unchanged 5k balanced holdout. The 30k v2 render adds the
# controlled pear distribution; the 10k supplement adds the true white tube face.
OUTPUT_DIR = (
    "output/gdrn/ycbvNewPbr/"
    "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
    "new_objects_11_no_peach_corpus120k_balancedval_scratch40e_bs32_pose_safe_v3"
)

DATASETS = dict(
    TRAIN=(
        "ycbv_new_11_no_peach_author_authors_randomized_30000_train30k",
        "ycbv_new_11_no_peach_author_pilemix70_newfocus_30000_train30k",
        "ycbv_new_11_no_peach_author_pilemix70_newfocus_v2_30000_train30k",
        "ycbv_new_11_no_peach_author_toothpaste_whitefocus_10000_train10k",
        "ycbv_new_11_no_peach_author30k_old20_train15k",
    ),
    TEST=("ycbv_new_11_no_peach_author30k_old20_val5k_balanced",),
    DET_FILES_TEST=(),
    SYM_OBJS=["033_golf_ball"],
)

MODEL = dict(
    WEIGHTS="",
    POSE_NET=dict(
        NUM_CLASSES=11,
        XYZ_ONLINE=False,
        BACKBONE=dict(INIT_CFG=dict(pretrained=True)),
    ),
)

SOLVER = dict(
    TOTAL_EPOCHS=40,
    CHECKPOINT_PERIOD=1,
    CHECKPOINT_BY_EPOCH=True,
    MAX_TO_KEEP=10,
)

VAL = dict(
    DATASET_NAME="ycbv33_corpus120k_no_peach_balanced",
    SPLIT="train_pbr",
    SPLIT_TYPE="val5k_50author_50lab",
    ERROR_TYPES="vsd,mspd,mssd",
    USE_BOP=True,
    SAVE_BOP_CSV_ONLY=True,
    N_TOP=1,
)
