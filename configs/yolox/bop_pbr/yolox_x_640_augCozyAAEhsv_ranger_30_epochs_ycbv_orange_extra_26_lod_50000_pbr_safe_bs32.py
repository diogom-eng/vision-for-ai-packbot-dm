import importlib.util
import os.path as osp
import sys

import torch
from detectron2.solver.build import get_default_optimizer_params
from detectron2.config import LazyCall as L

from .yolox_base import train, val, test, model, dataloader, optimizer, lr_config, DATASETS  # noqa
from det.yolox.data.datasets import dataset_factory
from lib.torch_utils.solver.ranger import Ranger

PROJ_ROOT = osp.normpath(osp.join(osp.dirname(osp.abspath(__file__)), "../../.."))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

YCBV_ORANGE_PBR_PATH = osp.join(PROJ_ROOT, "tools/object_pipeline/ycbv_orange_extra_pbr.py")
spec = importlib.util.spec_from_file_location("ycbv_orange_extra_pbr", YCBV_ORANGE_PBR_PATH)
ycbv_orange_extra_pbr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ycbv_orange_extra_pbr)


# Register the custom dataset module without editing the original dataset factory file.
dataset_factory.ycbv_orange_extra_pbr = ycbv_orange_extra_pbr
if "ycbv_orange_extra_pbr" not in dataset_factory._DSET_MOD_NAMES:
    dataset_factory._DSET_MOD_NAMES.append("ycbv_orange_extra_pbr")

train.update(
    output_dir=osp.abspath(__file__).replace("configs", "output", 1)[0:-3],
    exp_name=osp.split(osp.abspath(__file__))[1][0:-3],
)
train.amp.enabled = True

model.backbone.depth = 1.33
model.backbone.width = 1.25
model.head.num_classes = 26

train.init_checkpoint = "pretrained_models/yolox/yolox_x.pth"

# Custom synthetic dataset: YCBV21 + orange + toothbrush + toothpaste + two egg cartons (26 classes).
DATASETS.TRAIN = ["ycbv_orange_extra_26_lod_50000_pbr"]
DATASETS.TEST = []

dataloader.train.dataset.lst.names = DATASETS.TRAIN
dataloader.train.dataset._target_ = ycbv_orange_extra_pbr.SafeBase_DatasetFromList
dataloader.train.total_batch_size = 32
dataloader.train.num_workers = 4

# Disable evaluation for this pose-safe 50000-image training run. The original ycbv_bop_test
# has only 21 classes, while this detector has 26.
test.test_dataset_names = DATASETS.TEST
dataloader.test = []
dataloader.evaluator = []

# color aug
dataloader.train.aug_wrapper.COLOR_AUG_PROB = 0.8
dataloader.train.aug_wrapper.COLOR_AUG_TYPE = "code"
dataloader.train.aug_wrapper.COLOR_AUG_CODE = (
    "Sequential(["
    "Sometimes(0.5, CoarseDropout( p=0.2, size_percent=0.05) ),"
    "Sometimes(0.4, GaussianBlur((0., 3.))),"
    "Sometimes(0.3, pillike.EnhanceSharpness(factor=(0., 50.))),"
    "Sometimes(0.3, pillike.EnhanceContrast(factor=(0.2, 50.))),"
    "Sometimes(0.5, pillike.EnhanceBrightness(factor=(0.1, 6.))),"
    "Sometimes(0.3, pillike.EnhanceColor(factor=(0., 20.))),"
    "Sometimes(0.5, Add((-25, 25), per_channel=0.3)),"
    "Sometimes(0.3, Invert(0.2, per_channel=True)),"
    "Sometimes(0.5, Multiply((0.6, 1.4), per_channel=0.5)),"
    "Sometimes(0.5, Multiply((0.6, 1.4))),"
    "Sometimes(0.1, AdditiveGaussianNoise(scale=10, per_channel=True)),"
    "Sometimes(0.5, iaa.contrast.LinearContrast((0.5, 2.2), per_channel=0.3)),"
    "], random_order=True)"
)

dataloader.train.aug_wrapper.AUG_HSV_PROB = 1.0
dataloader.train.aug_wrapper.HSV_H = 0.015
dataloader.train.aug_wrapper.HSV_S = 0.7
dataloader.train.aug_wrapper.HSV_V = 0.4
dataloader.train.aug_wrapper.FORMAT = "RGB"

optimizer = L(Ranger)(
    params=L(get_default_optimizer_params)(
        weight_decay_norm=0.0,
        weight_decay_bias=0.0,
    ),
    lr=0.001,
    weight_decay=0,
)

train.total_epochs = 30
train.no_aug_epochs = 15
train.checkpointer = dict(period=2, max_to_keep=10)
