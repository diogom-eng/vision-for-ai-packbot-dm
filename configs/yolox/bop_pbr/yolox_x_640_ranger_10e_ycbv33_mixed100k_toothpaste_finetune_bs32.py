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

# Full 100k corpus with frozen 90/10 splits per source domain. The original
# 80k replay prevents the two toothpaste-focused domains from dominating.
DATASETS.TRAIN = [
    "ycbv33_multidomain_physics_50000_pbr_train45k",
    "ycbv33_author_pilemix70_newfocus_30000_pbr_train27k",
    "ycbv33_author_toothpaste_whitefocus_10000_pbr_train9k",
    "ycbv33_author_toothpaste_blue_red_10000_pbr_train9k",
]
DATASETS.TEST = [
    "ycbv33_multidomain_physics_50000_pbr_val5k",
    "ycbv33_author_pilemix70_newfocus_30000_pbr_val3k",
    "ycbv33_author_toothpaste_whitefocus_10000_pbr_val1k",
    "ycbv33_author_toothpaste_blue_red_10000_pbr_val1k",
]
dataloader.train.dataset.lst.names = DATASETS.TRAIN
dataloader.train.num_workers = int(os.environ.get("YOLOX_NUM_WORKERS", "4"))
test.test_dataset_names = DATASETS.TEST

train.init_checkpoint = (
    "output/yolox/bop_pbr/"
    "yolox_x_640_ranger_20e_ycbv33_old45k_pilemix27k_finetune_bs32/"
    "model_best_balanced_weights_only.pth"
)

# The previous 90k run regressed at 2e-4. This short low-LR adaptation follows
# the audited 2e-5..5e-5 range and evaluates every epoch for early selection.
optimizer.lr = 0.00005
train.total_epochs = 10
train.warmup_epochs = 1
train.no_aug_epochs = 2
train.checkpointer = dict(period=1, max_to_keep=12)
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
