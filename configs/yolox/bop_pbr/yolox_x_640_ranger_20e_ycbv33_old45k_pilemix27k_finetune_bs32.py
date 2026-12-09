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


train.update(
    output_dir=osp.abspath(__file__).replace("configs", "output", 1)[0:-3],
    exp_name=osp.split(osp.abspath(__file__))[1][0:-3],
)

# Fine-tune all 33 detector classes on 45k old-domain and 27k new pile-focused
# images. Keep validation domains separate so regressions remain visible.
DATASETS.TRAIN = [
    "ycbv33_multidomain_physics_50000_pbr_train45k",
    "ycbv33_author_pilemix70_newfocus_30000_pbr_train27k",
]
DATASETS.TEST = [
    "ycbv33_multidomain_physics_50000_pbr_val5k",
    "ycbv33_author_pilemix70_newfocus_30000_pbr_val3k",
]
dataloader.train.dataset.lst.names = DATASETS.TRAIN
dataloader.train.num_workers = int(os.environ.get("YOLOX_NUM_WORKERS", "4"))
test.test_dataset_names = DATASETS.TEST

train.init_checkpoint = "output/checkpoints/yolox_33/model_final_weights_only.pth"
optimizer.lr = 0.0002
train.total_epochs = 20
train.warmup_epochs = 1
train.no_aug_epochs = 5
train.checkpointer = dict(period=2, max_to_keep=12)
train.eval_period = 2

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
