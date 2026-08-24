_base_ = ["./new_objects_12_authors40e.py"]

# Inference receives YOLO boxes directly and does not need the 50k training
# dataset to be present on the lab PC.
DATASETS = dict(
    TRAIN=(),
    TEST=(),
    DET_FILES_TEST=(),
    SYM_OBJS=["033_golf_ball"],
)

TEST = dict(
    EVAL_PERIOD=0,
    VIS=False,
    TEST_BBOX_TYPE="est",
)
