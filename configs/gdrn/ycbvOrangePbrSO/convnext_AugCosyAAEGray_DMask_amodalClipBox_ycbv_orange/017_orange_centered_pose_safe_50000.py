import importlib.util
import os.path as osp
import sys

_base_ = "../../ycbvPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv/002_master_chef_can.py"

PROJ_ROOT = osp.abspath(osp.curdir)
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

from core.gdrn_modeling.datasets import dataset_factory

YCBV_ORANGE_PBR_PATH = osp.join(PROJ_ROOT, "tools/ycb_custom/gdrn_ycbv_orange_pbr.py")
_orange_spec = importlib.util.spec_from_file_location("gdrn_ycbv_orange_pbr", YCBV_ORANGE_PBR_PATH)
_gdrn_ycbv_orange_pbr = importlib.util.module_from_spec(_orange_spec)
_orange_spec.loader.exec_module(_gdrn_ycbv_orange_pbr)

dataset_factory.gdrn_ycbv_orange_pbr = _gdrn_ycbv_orange_pbr
if "gdrn_ycbv_orange_pbr" not in dataset_factory._DSET_MOD_NAMES:
    dataset_factory._DSET_MOD_NAMES.append("gdrn_ycbv_orange_pbr")

del _orange_spec, _gdrn_ycbv_orange_pbr, dataset_factory, importlib, sys

OUTPUT_DIR = "output/gdrn/ycbvOrangePbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_orange/017_orange_centered_pose_safe_50000"

DATASETS = dict(
    TRAIN=("ycbv_orange_017_orange_centered_pose_safe_50000_train_pbr",),
    TEST=(),
    DET_FILES_TEST=(),
    SYM_OBJS=[],
)

TEST = dict(EVAL_PERIOD=0, VIS=False, TEST_BBOX_TYPE="gt")

MODEL = dict(
    POSE_NET=dict(
        XYZ_ONLINE=False,
    ),
)
