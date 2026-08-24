import importlib.util
import os.path as osp
import sys

_base_ = ["../../ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py"]

PROJ_ROOT = osp.abspath(osp.curdir)
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

from core.gdrn_modeling.datasets import dataset_factory

DATASET_MODULE_PATH = osp.join(PROJ_ROOT, "tools/object_pipeline/gdrn_ycbv_new_pbr.py")
_spec = importlib.util.spec_from_file_location("gdrn_ycbv_new_pbr", DATASET_MODULE_PATH)
_gdrn_ycbv_new_pbr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gdrn_ycbv_new_pbr)

dataset_factory.gdrn_ycbv_new_pbr = _gdrn_ycbv_new_pbr
if "gdrn_ycbv_new_pbr" not in dataset_factory._DSET_MOD_NAMES:
    dataset_factory._DSET_MOD_NAMES.append("gdrn_ycbv_new_pbr")

del _spec, _gdrn_ycbv_new_pbr, dataset_factory, importlib, sys

OUTPUT_DIR = "output/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12"

INPUT = dict(CHANGE_BG_PROB=0.0)

DATASETS = dict(
    TRAIN=("ycbv_new_12_pose_safe_50000_train_pbr",),
    TEST=(),
    DET_FILES_TEST=(),
    SYM_OBJS=["033_golf_ball"],
)

DATALOADER = dict(NUM_WORKERS=4)

SOLVER = dict(
    IMS_PER_BATCH=32,
    TOTAL_EPOCHS=30,
)

TEST = dict(EVAL_PERIOD=0, VIS=False, TEST_BBOX_TYPE="gt")

MODEL = dict(
    LOAD_DETS_TEST=False,
    POSE_NET=dict(
        NUM_CLASSES=12,
        XYZ_ONLINE=False,
    ),
)
