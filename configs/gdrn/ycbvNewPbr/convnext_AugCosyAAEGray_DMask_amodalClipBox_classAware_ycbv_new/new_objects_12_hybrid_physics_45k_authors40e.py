_base_ = ["./new_objects_12_authors40e.py"]

# 30k general physics scenes + 15k lab scenes for training. The final 5k
# lab scenes are held out for checkpoint selection and BOP pose metrics.
OUTPUT_DIR = (
    "output/gdrn/ycbvNewPbr/"
    "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
    "new_objects_12_hybrid_physics_45k_authors40e"
)

DATASETS = dict(
    TRAIN=("ycbv_new_12_hybrid_physics_50000_train45k",),
    TEST=("ycbv_new_12_hybrid_physics_50000_val5k",),
    DET_FILES_TEST=(),
    SYM_OBJS=["033_golf_ball"],
)

TEST = dict(
    EVAL_PERIOD=0,
    VIS=False,
    TEST_BBOX_TYPE="gt",
    USE_PNP=False,
)

SOLVER = dict(
    MAX_TO_KEEP=9,
)

VAL = dict(
    DATASET_NAME="ycbv33_hybrid_physics_50000",
    SPLIT="train_pbr",
    SPLIT_TYPE="val5k",
    ERROR_TYPES="vsd,mspd,mssd",
    USE_BOP=True,
    SAVE_BOP_CSV_ONLY=True,
    N_TOP=1,
)
