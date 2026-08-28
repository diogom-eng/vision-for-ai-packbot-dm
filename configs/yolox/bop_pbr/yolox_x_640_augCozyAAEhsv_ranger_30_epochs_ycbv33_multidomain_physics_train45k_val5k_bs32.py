import os.path as osp

from detectron2.config import LazyCall as L
from detectron2.data import get_detection_dataset_dicts

from .yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_orange_extra_fruit_33_pose_safe_50000_pbr_safe_train45k_val5k_bs32 import (
    DATASETS,
    dataloader,
    lr_config,
    model,
    optimizer,
    test,
    train,
    val,
)
from det.yolox.data import ValTransform, build_yolox_test_loader
from det.yolox.data.datasets import Base_DatasetFromList
from det.yolox.evaluators import YOLOX_COCOEvaluator


train.update(
    output_dir=osp.abspath(__file__).replace("configs", "output", 1)[0:-3],
    exp_name=osp.split(osp.abspath(__file__))[1][0:-3],
)

DATASETS.TRAIN = ["ycbv33_multidomain_physics_50000_pbr_train45k"]
DATASETS.TEST = ["ycbv33_multidomain_physics_50000_pbr_val5k"]
dataloader.train.dataset.lst.names = DATASETS.TRAIN
test.test_dataset_names = DATASETS.TEST

# Validate and retain every fifth epoch, then publish the checkpoint with the
# highest COCO bbox AP. The final epoch is never assumed to be the best one.
train.checkpointer = dict(period=5, max_to_keep=7)
train.eval_period = 5

dataloader.test = [
    L(build_yolox_test_loader)(
        dataset=L(Base_DatasetFromList)(
            split="test",
            lst=L(get_detection_dataset_dicts)(names=test_dataset_name, filter_empty=False),
            img_size="${test.test_size}",
            preproc=L(ValTransform)(legacy=False),
        ),
        total_batch_size=1,
        num_workers=4,
        pin_memory=True,
    )
    for test_dataset_name in test.test_dataset_names
]

dataloader.evaluator = [
    L(YOLOX_COCOEvaluator)(dataset_name=test_dataset_name, filter_scene=False)
    for test_dataset_name in test.test_dataset_names
]
