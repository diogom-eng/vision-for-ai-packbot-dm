import os
import os.path as osp

from detectron2.config import LazyCall as L
from detectron2.data import get_detection_dataset_dicts

from .yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv33_multidomain_physics_train45k_val5k_bs32 import (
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


default_output_dir = osp.abspath(__file__).replace("configs", "output", 1)[0:-3]
train.update(
    output_dir=os.environ.get("YOLOX_OUTPUT_DIR", default_output_dir),
    exp_name=osp.split(osp.abspath(__file__))[1][0:-3],
)

# This is the exact image corpus used by the 120k pose experiment:
# 115k training images and the same 5k balanced author/lab holdout.
DATASETS.TRAIN = [
    "ycbv33_author_authors_randomized_30000_pbr_train30k",
    "ycbv33_author_pilemix70_newfocus_30000_pbr_train30k",
    "ycbv33_author_pilemix70_newfocus_v2_30000_pbr_train30k",
    "ycbv33_author_toothpaste_whitefocus_10000_pbr_train10k",
    "ycbv33_multidomain_physics_50000_pbr_train15k_pose120k",
]
DATASETS.TEST = [
    "ycbv33_multidomain_physics_50000_pbr_val5k_balanced_pose120k",
]
dataloader.train.dataset.lst.names = DATASETS.TRAIN
dataloader.train.num_workers = int(os.environ.get("YOLOX_NUM_WORKERS", "4"))
test.test_dataset_names = DATASETS.TEST

train.init_checkpoint = (
    "output/checkpoints/yolox_33_mixed100k_toothpaste_best/"
    "model_best_balanced_weights_only.pth"
)

optimizer.lr = 0.00005
train.total_epochs = 10
train.warmup_epochs = 1
train.no_aug_epochs = 2
train.checkpointer = dict(period=1, max_to_keep=6)
train.eval_period = 1

dataloader.test = [
    L(build_yolox_test_loader)(
        dataset=L(Base_DatasetFromList)(
            split="test",
            lst=L(get_detection_dataset_dicts)(names=name, filter_empty=False),
            img_size="${test.test_size}",
            preproc=L(ValTransform)(legacy=False),
        ),
        total_batch_size=1,
        num_workers=4,
        pin_memory=True,
    )
    for name in test.test_dataset_names
]
dataloader.evaluator = [
    L(YOLOX_COCOEvaluator)(dataset_name=name, filter_scene=False)
    for name in test.test_dataset_names
]
