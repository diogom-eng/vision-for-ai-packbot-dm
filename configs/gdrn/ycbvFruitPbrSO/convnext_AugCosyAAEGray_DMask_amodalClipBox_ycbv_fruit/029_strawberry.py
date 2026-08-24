import importlib.util
import os.path as osp
import sys

_base_ = "../../ycbvPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv/002_master_chef_can.py"

PROJ_ROOT = osp.abspath(osp.curdir)
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

from core.gdrn_modeling.datasets import dataset_factory

DATASET_MODULE_PATH = osp.join(PROJ_ROOT, "tools/object_pipeline/gdrn_ycbv_fruit_pbr.py")
_extra_spec = importlib.util.spec_from_file_location("gdrn_ycbv_fruit_pbr", DATASET_MODULE_PATH)
_gdrn_ycbv_fruit_pbr = importlib.util.module_from_spec(_extra_spec)
_extra_spec.loader.exec_module(_gdrn_ycbv_fruit_pbr)

dataset_factory.gdrn_ycbv_fruit_pbr = _gdrn_ycbv_fruit_pbr
if "gdrn_ycbv_fruit_pbr" not in dataset_factory._DSET_MOD_NAMES:
    dataset_factory._DSET_MOD_NAMES.append("gdrn_ycbv_fruit_pbr")

del _extra_spec, _gdrn_ycbv_fruit_pbr, dataset_factory, importlib, sys

OUTPUT_DIR = "output/gdrn/ycbvFruitPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_fruit/029_strawberry"

INPUT = dict(CHANGE_BG_PROB=0.0)

DATASETS = dict(
    TRAIN=("ycbv_fruit_029_strawberry_pose_safe_50000_train_pbr",),
    TEST=(),
    DET_FILES_TEST=(),
    SYM_OBJS=[],
)

DATALOADER = dict(NUM_WORKERS=4)

SOLVER = dict(
    IMS_PER_BATCH=32,
    TOTAL_EPOCHS=30,
)

TEST = dict(EVAL_PERIOD=0, VIS=False, TEST_BBOX_TYPE="gt")

MODEL = dict(
    POSE_NET=dict(
        XYZ_ONLINE=False,
    ),
)
