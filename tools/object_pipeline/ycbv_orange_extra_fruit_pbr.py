import hashlib
import logging
import os
import os.path as osp
import sys
import time
from collections import OrderedDict

import mmcv
import numpy as np
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode
from det.yolox.data.datasets import Base_DatasetFromList as YOLOXBaseDatasetFromList
from tqdm import tqdm
from transforms3d.quaternions import mat2quat

cur_dir = osp.dirname(osp.abspath(__file__))
PROJ_ROOT = osp.normpath(osp.join(cur_dir, "../.."))
sys.path.insert(0, PROJ_ROOT)

import ref
from lib.pysixd import misc
from lib.utils.mask_utils import binary_mask_to_rle
from lib.utils.utils import dprint, lazy_property


logger = logging.getLogger(__name__)
DATASETS_ROOT = osp.normpath(osp.join(PROJ_ROOT, "datasets"))

ORANGE_OBJ_ID = 22
ORANGE_NAME = "017_orange"
EXTRA_ID2OBJ = {
    23: "102_toothbrush",
    24: "103_toothpaste",
    25: "100_egg_carton",
    26: "100_half_egg_carton",
}
FRUIT_ID2OBJ = {
    27: "027_apple",
    28: "028_lemon",
    29: "029_strawberry",
    30: "030_pear",
    31: "031_peach",
    32: "032_plum",
    33: "033_golf_ball",
}
YCBV_ORANGE_EXTRA_FRUIT_OBJECTS = ref.ycbv.objects + [ORANGE_NAME] + list(EXTRA_ID2OBJ.values()) + list(FRUIT_ID2OBJ.values())
YCBV_ORANGE_EXTRA_FRUIT_ID2OBJ = dict(ref.ycbv.id2obj)
YCBV_ORANGE_EXTRA_FRUIT_ID2OBJ[ORANGE_OBJ_ID] = ORANGE_NAME
YCBV_ORANGE_EXTRA_FRUIT_ID2OBJ.update(EXTRA_ID2OBJ)
YCBV_ORANGE_EXTRA_FRUIT_ID2OBJ.update(FRUIT_ID2OBJ)
YCBV_ORANGE_EXTRA_FRUIT_OBJ2ID = {name: obj_id for obj_id, name in YCBV_ORANGE_EXTRA_FRUIT_ID2OBJ.items()}
MULTIDOMAIN_SCENE_SIZES = {
    **{scene_id: (480, 640) for scene_id in list(range(40)) + list(range(45, 49))},
    **{scene_id: (360, 640) for scene_id in list(range(40, 45)) + [49]},
}


def bbox3d_from_model_info(model_info):
    minx = model_info["min_x"] * 0.001
    miny = model_info["min_y"] * 0.001
    minz = model_info["min_z"] * 0.001
    maxx = (model_info["min_x"] + model_info["size_x"]) * 0.001
    maxy = (model_info["min_y"] + model_info["size_y"]) * 0.001
    maxz = (model_info["min_z"] + model_info["size_z"]) * 0.001
    avgx = (minx + maxx) * 0.5
    avgy = (miny + maxy) * 0.5
    avgz = (minz + maxz) * 0.5
    return np.array(
        [
            [maxx, maxy, maxz],
            [minx, maxy, maxz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, maxy, minz],
            [minx, maxy, minz],
            [minx, miny, minz],
            [maxx, miny, minz],
            [avgx, avgy, avgz],
        ],
        dtype=np.float32,
    )


class SafeBase_DatasetFromList(YOLOXBaseDatasetFromList):
    def _get_sample_dict(self, idx):
        if not isinstance(idx, int):
            idx = int(idx)
        dataset_len = len(self)
        if idx < 0 or idx >= dataset_len:
            idx = idx % dataset_len
        return super()._get_sample_dict(idx)


class YCBVOrangeExtraFruitPBRDataset:
    def __init__(self, data_cfg):
        self.name = data_cfg["name"]
        self.data_cfg = data_cfg
        self.objs = data_cfg["objs"]
        self.dataset_root = data_cfg["dataset_root"]
        self.models_root = data_cfg["models_root"]
        self.orange_models_root = data_cfg["orange_models_root"]
        self.extra_models_root = data_cfg["extra_models_root"]
        self.fruit_models_root = data_cfg["fruit_models_root"]
        self.xyz_root = data_cfg.get("xyz_root", osp.join(self.dataset_root, "xyz_crop"))
        self.with_masks = data_cfg["with_masks"]
        self.with_depth = data_cfg["with_depth"]
        self.height = data_cfg["height"]
        self.width = data_cfg["width"]
        self.scene_image_sizes = data_cfg.get("scene_image_sizes", {})
        self.cache_dir = data_cfg.get("cache_dir", osp.join(PROJ_ROOT, ".cache"))
        self.use_cache = data_cfg.get("use_cache", True)
        self.num_to_load = data_cfg["num_to_load"]
        self.filter_invalid = data_cfg.get("filter_invalid", True)
        self.scene_ids = data_cfg.get("scene_ids", None)
        self.image_id_ranges = data_cfg.get("image_id_ranges", {})

        assert osp.exists(self.dataset_root), self.dataset_root
        self.cat_ids = [YCBV_ORANGE_EXTRA_FRUIT_OBJ2ID[obj_name] for obj_name in self.objs]
        self.cat2label = {cat_id: idx for idx, cat_id in enumerate(self.cat_ids)}
        self.label2cat = {label: cat for cat, label in self.cat2label.items()}
        self.obj2label = OrderedDict((obj, obj_id) for obj_id, obj in enumerate(self.objs))
        self.scenes = sorted(
            scene
            for scene in os.listdir(self.dataset_root)
            if osp.isdir(osp.join(self.dataset_root, scene))
            and osp.exists(osp.join(self.dataset_root, scene, "scene_gt.json"))
        )
        if self.scene_ids is not None:
            keep_scenes = {f"{int(scene_id):06d}" for scene_id in self.scene_ids}
            self.scenes = [scene for scene in self.scenes if scene in keep_scenes]

    def __call__(self):
        hashed_file_name = hashlib.md5(
            (
                "".join([str(fn) for fn in self.objs])
                + "dataset_dicts_{}_{}_{}_{}_{}".format(
                    self.name,
                    self.dataset_root,
                    self.with_masks,
                    self.with_depth,
                    __name__,
                )
            ).encode("utf-8")
        ).hexdigest()
        cache_path = osp.join(self.cache_dir, "dataset_dicts_{}_{}.pkl".format(self.name, hashed_file_name))

        if osp.exists(cache_path) and self.use_cache:
            logger.info("load cached dataset dicts from {}".format(cache_path))
            return mmcv.load(cache_path)

        t_start = time.perf_counter()
        logger.info("loading dataset dicts: {}".format(self.name))
        dataset_dicts = []
        self.num_instances_without_valid_segmentation = 0
        self.num_instances_without_valid_box = 0

        for scene in tqdm(self.scenes):
            scene_id = int(scene)
            scene_root = osp.join(self.dataset_root, scene)
            gt_dict = mmcv.load(osp.join(scene_root, "scene_gt.json"))
            gt_info_dict = mmcv.load(osp.join(scene_root, "scene_gt_info.json"))
            cam_dict = mmcv.load(osp.join(scene_root, "scene_camera.json"))

            for str_im_id in tqdm(gt_dict, postfix=f"{scene_id}"):
                int_im_id = int(str_im_id)
                image_id_range = self.image_id_ranges.get(
                    scene_id, self.image_id_ranges.get(str(scene_id))
                )
                if image_id_range is not None:
                    start, end = image_id_range
                    if not int(start) <= int_im_id < int(end):
                        continue
                rgb_path = osp.join(scene_root, "rgb/{:06d}.jpg").format(int_im_id)
                depth_path = osp.join(scene_root, "depth/{:06d}.png".format(int_im_id))
                assert osp.exists(rgb_path), rgb_path
                assert osp.exists(depth_path), depth_path

                K = np.array(cam_dict[str_im_id]["cam_K"], dtype=np.float32).reshape(3, 3)
                depth_factor = 1000.0 / cam_dict[str_im_id]["depth_scale"]
                record = {
                    "dataset_name": self.name,
                    "file_name": osp.relpath(rgb_path, PROJ_ROOT),
                    "depth_file": osp.relpath(depth_path, PROJ_ROOT),
                    "height": self._image_size(scene_id)[0],
                    "width": self._image_size(scene_id)[1],
                    "image_id": scene_id * 1000000 + int_im_id,
                    "scene_im_id": f"{scene_id}/{int_im_id}",
                    "cam": K,
                    "depth_factor": depth_factor,
                    "img_type": "syn_pbr",
                }

                insts = []
                for anno_i, anno in enumerate(gt_dict[str_im_id]):
                    obj_id = anno["obj_id"]
                    if obj_id not in self.cat_ids:
                        continue
                    cur_label = self.cat2label[obj_id]
                    R = np.array(anno["cam_R_m2c"], dtype="float32").reshape(3, 3)
                    t = np.array(anno["cam_t_m2c"], dtype="float32") / 1000.0
                    pose = np.hstack([R, t.reshape(3, 1)])
                    quat = mat2quat(R).astype("float32")
                    proj = (record["cam"] @ t.T).T
                    proj = proj[:2] / proj[2]

                    bbox_visib = gt_info_dict[str_im_id][anno_i]["bbox_visib"]
                    bbox_obj = gt_info_dict[str_im_id][anno_i]["bbox_obj"]
                    x1, y1, w, h = bbox_visib
                    if self.filter_invalid and (h <= 1 or w <= 1):
                        self.num_instances_without_valid_box += 1
                        continue

                    mask_file = osp.join(scene_root, "mask/{:06d}_{:06d}.png".format(int_im_id, anno_i))
                    mask_visib_file = osp.join(scene_root, "mask_visib/{:06d}_{:06d}.png".format(int_im_id, anno_i))
                    assert osp.exists(mask_file), mask_file
                    assert osp.exists(mask_visib_file), mask_visib_file

                    mask_single = mmcv.imread(mask_visib_file, "unchanged")
                    area = mask_single.sum()
                    if area <= 64:
                        self.num_instances_without_valid_segmentation += 1
                        continue
                    mask_rle = binary_mask_to_rle(mask_single, compressed=True)
                    mask_full = mmcv.imread(mask_file, "unchanged").astype("bool")
                    mask_full_rle = binary_mask_to_rle(mask_full, compressed=True)

                    inst = {
                        "category_id": cur_label,
                        "bbox": bbox_obj,
                        "bbox_mode": BoxMode.XYWH_ABS,
                        "pose": pose,
                        "quat": quat,
                        "trans": t,
                        "centroid_2d": proj,
                        "segmentation": mask_rle,
                        "mask_full": mask_full_rle,
                        "visib_fract": gt_info_dict[str_im_id][anno_i].get("visib_fract", 1.0),
                        "xyz_path": osp.join(self.xyz_root, f"{scene_id:06d}/{int_im_id:06d}_{anno_i:06d}-xyz.pkl"),
                        "model_info": self.models_info[str(obj_id)],
                        "bbox3d_and_center": self.models[cur_label]["bbox3d_and_center"],
                    }
                    insts.append(inst)

                if len(insts) == 0:
                    continue
                record["annotations"] = insts
                dataset_dicts.append(record)

        if self.num_to_load > 0:
            self.num_to_load = min(int(self.num_to_load), len(dataset_dicts))
            dataset_dicts = dataset_dicts[: self.num_to_load]

        logger.info("loaded {} dataset dicts, using {}s".format(len(dataset_dicts), time.perf_counter() - t_start))
        mmcv.mkdir_or_exist(osp.dirname(cache_path))
        mmcv.dump(dataset_dicts, cache_path, protocol=4)
        logger.info("Dumped dataset_dicts to {}".format(cache_path))
        return dataset_dicts

    @lazy_property
    def models_info(self):
        models_info = mmcv.load(osp.join(self.models_root, "models_info.json"))
        orange_models_info = mmcv.load(osp.join(self.orange_models_root, "models_info.json"))
        orange_key = str(ORANGE_OBJ_ID) if str(ORANGE_OBJ_ID) in orange_models_info else "17"
        models_info[str(ORANGE_OBJ_ID)] = orange_models_info[orange_key]
        extra_info = mmcv.load(osp.join(self.extra_models_root, "models_info.json"))
        for obj_id in EXTRA_ID2OBJ:
            models_info[str(obj_id)] = extra_info[str(obj_id)]
        fruit_info = mmcv.load(osp.join(self.fruit_models_root, "models_info.json"))
        for obj_id in FRUIT_ID2OBJ:
            models_info[str(obj_id)] = fruit_info[str(obj_id)]
        return models_info

    @lazy_property
    def models(self):
        return [{"bbox3d_and_center": bbox3d_from_model_info(self.models_info[str(obj_id)])} for obj_id in self.cat_ids]

    def image_aspect_ratio(self):
        return self.width / self.height

    def _image_size(self, scene_id):
        size = self.scene_image_sizes.get(str(scene_id), self.scene_image_sizes.get(scene_id))
        if size is None:
            return self.height, self.width
        return int(size[0]), int(size[1])


def get_ycbv_orange_extra_fruit_metadata(obj_names):
    sym_infos = {}
    ycbv_models_info = ref.ycbv.get_models_info()
    for idx, obj_name in enumerate(obj_names):
        if obj_name == ORANGE_NAME or obj_name in EXTRA_ID2OBJ.values() or obj_name in FRUIT_ID2OBJ.values():
            sym_infos[idx] = None
            continue
        obj_id = ref.ycbv.obj2id[obj_name]
        model_info = ycbv_models_info[str(obj_id)]
        if "symmetries_discrete" in model_info or "symmetries_continuous" in model_info:
            sym_transforms = misc.get_symmetry_transformations(model_info, max_sym_disc_step=0.01)
            sym_infos[idx] = np.array([sym["R"] for sym in sym_transforms], dtype=np.float32)
        else:
            sym_infos[idx] = None
    return {"thing_classes": obj_names, "sym_infos": sym_infos}


SPLITS_YCBV_ORANGE_EXTRA_FRUIT_PBR = dict(
    ycbv_orange_extra_fruit_30_pose_safe_50000_pbr=dict(
        name="ycbv_orange_extra_fruit_30_pose_safe_50000_pbr",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_fruit_30_pose_safe_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_fruit_30_pose_safe_50000/train_pbr/xyz_crop"),
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv_orange_extra_fruit_33_pose_safe_50000_pbr=dict(
        name="ycbv_orange_extra_fruit_33_pose_safe_50000_pbr",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr/xyz_crop"),
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv_orange_extra_fruit_33_pose_safe_50000_pbr_train45k=dict(
        name="ycbv_orange_extra_fruit_33_pose_safe_50000_pbr_train45k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr/xyz_crop"),
        scene_ids=list(range(45)),
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv_orange_extra_fruit_33_pose_safe_50000_pbr_val5k=dict(
        name="ycbv_orange_extra_fruit_33_pose_safe_50000_pbr_val5k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr/xyz_crop"),
        scene_ids=list(range(45, 50)),
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_realsense_physics_50000_pbr=dict(
        name="ycbv33_realsense_physics_50000_pbr",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr/xyz_crop"),
        with_masks=True,
        with_depth=True,
        height=360,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_realsense_physics_50000_pbr_train45k=dict(
        name="ycbv33_realsense_physics_50000_pbr_train45k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr/xyz_crop"),
        scene_ids=list(range(45)),
        with_masks=True,
        with_depth=True,
        height=360,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_realsense_physics_50000_pbr_val5k=dict(
        name="ycbv33_realsense_physics_50000_pbr_val5k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr/xyz_crop"),
        scene_ids=list(range(45, 50)),
        with_masks=True,
        with_depth=True,
        height=360,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_hybrid_physics_50000_pbr=dict(
        name="ycbv33_hybrid_physics_50000_pbr",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_hybrid_physics_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_hybrid_physics_50000/train_pbr/xyz_crop"),
        with_masks=True,
        with_depth=True,
        height=360,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_hybrid_physics_50000_pbr_train45k=dict(
        name="ycbv33_hybrid_physics_50000_pbr_train45k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_hybrid_physics_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_hybrid_physics_50000/train_pbr/xyz_crop"),
        scene_ids=list(range(45)),
        with_masks=True,
        with_depth=True,
        height=360,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_hybrid_physics_50000_pbr_val5k=dict(
        name="ycbv33_hybrid_physics_50000_pbr_val5k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_hybrid_physics_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_hybrid_physics_50000/train_pbr/xyz_crop"),
        scene_ids=list(range(45, 50)),
        with_masks=True,
        with_depth=True,
        height=360,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_multidomain_physics_50000_pbr_train45k=dict(
        name="ycbv33_multidomain_physics_50000_pbr_train45k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_multidomain_physics_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_multidomain_physics_50000/train_pbr/xyz_crop"),
        scene_ids=list(range(45)),
        scene_image_sizes=MULTIDOMAIN_SCENE_SIZES,
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_multidomain_physics_50000_pbr_val5k=dict(
        name="ycbv33_multidomain_physics_50000_pbr_val5k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_multidomain_physics_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_multidomain_physics_50000/train_pbr/xyz_crop"),
        scene_ids=list(range(45, 50)),
        scene_image_sizes=MULTIDOMAIN_SCENE_SIZES,
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_author_pilemix70_newfocus_30000_pbr_train27k=dict(
        name="ycbv33_author_pilemix70_newfocus_30000_pbr_train27k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_author_pilemix70_newfocus_30000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(
            DATASETS_ROOT, "BOP_DATASETS/ycbv33_author_pilemix70_newfocus_30000/train_pbr/xyz_crop"
        ),
        scene_ids=list(range(27)),
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_author_pilemix70_newfocus_30000_pbr_val3k=dict(
        name="ycbv33_author_pilemix70_newfocus_30000_pbr_val3k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_author_pilemix70_newfocus_30000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(
            DATASETS_ROOT, "BOP_DATASETS/ycbv33_author_pilemix70_newfocus_30000/train_pbr/xyz_crop"
        ),
        scene_ids=list(range(27, 30)),
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_author_toothpaste_whitefocus_10000_pbr_train9k=dict(
        name="ycbv33_author_toothpaste_whitefocus_10000_pbr_train9k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(
            DATASETS_ROOT,
            "BOP_DATASETS/ycbv33_author_pilemix70_toothpaste_whitefocus_10000/train_pbr",
        ),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(
            DATASETS_ROOT,
            "BOP_DATASETS/ycbv33_author_pilemix70_toothpaste_whitefocus_10000/train_pbr/xyz_crop",
        ),
        scene_ids=list(range(9)),
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_author_toothpaste_whitefocus_10000_pbr_val1k=dict(
        name="ycbv33_author_toothpaste_whitefocus_10000_pbr_val1k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(
            DATASETS_ROOT,
            "BOP_DATASETS/ycbv33_author_pilemix70_toothpaste_whitefocus_10000/train_pbr",
        ),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(
            DATASETS_ROOT,
            "BOP_DATASETS/ycbv33_author_pilemix70_toothpaste_whitefocus_10000/train_pbr/xyz_crop",
        ),
        scene_ids=[9],
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_author_toothpaste_blue_red_10000_pbr_train9k=dict(
        name="ycbv33_author_toothpaste_blue_red_10000_pbr_train9k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(
            DATASETS_ROOT,
            "BOP_DATASETS/ycbv33_author_pilemix70_toothpaste_blue_red_10000/train_pbr",
        ),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        scene_ids=list(range(9)),
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
    ycbv33_author_toothpaste_blue_red_10000_pbr_val1k=dict(
        name="ycbv33_author_toothpaste_blue_red_10000_pbr_val1k",
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=osp.join(
            DATASETS_ROOT,
            "BOP_DATASETS/ycbv33_author_pilemix70_toothpaste_blue_red_10000/train_pbr",
        ),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        scene_ids=[9],
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    ),
)


def _add_pose120k_detector_split(
    name, dataset_name, scene_ids, image_id_ranges=None, scene_image_sizes=None
):
    dataset_root = osp.join(DATASETS_ROOT, f"BOP_DATASETS/{dataset_name}/train_pbr")
    SPLITS_YCBV_ORANGE_EXTRA_FRUIT_PBR[name] = dict(
        name=name,
        objs=YCBV_ORANGE_EXTRA_FRUIT_OBJECTS,
        dataset_root=dataset_root,
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv/models"),
        orange_models_root=osp.join(
            DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"
        ),
        extra_models_root=osp.join(
            DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"
        ),
        fruit_models_root=osp.join(
            DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"
        ),
        xyz_root=osp.join(dataset_root, "xyz_crop"),
        scene_ids=scene_ids,
        image_id_ranges=image_id_ranges or {},
        scene_image_sizes=scene_image_sizes or {},
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_orange_extra_fruit",
    )


_add_pose120k_detector_split(
    "ycbv33_author_authors_randomized_30000_pbr_train30k",
    "ycbv33_author_authors_randomized_30000",
    list(range(30)),
)
_add_pose120k_detector_split(
    "ycbv33_author_pilemix70_newfocus_30000_pbr_train30k",
    "ycbv33_author_pilemix70_newfocus_30000",
    list(range(30)),
)
_add_pose120k_detector_split(
    "ycbv33_author_pilemix70_newfocus_v2_30000_pbr_train30k",
    "ycbv33_author_pilemix70_newfocus_v2_30000",
    list(range(30)),
)
_add_pose120k_detector_split(
    "ycbv33_author_toothpaste_whitefocus_10000_pbr_train10k",
    "ycbv33_author_pilemix70_toothpaste_whitefocus_10000",
    list(range(10)),
)
_add_pose120k_detector_split(
    "ycbv33_multidomain_physics_50000_pbr_train15k_pose120k",
    "ycbv33_multidomain_physics_50000",
    list(range(30, 45)) + [47],
    image_id_ranges={44: (500, 1000), 47: (500, 1000)},
    scene_image_sizes=MULTIDOMAIN_SCENE_SIZES,
)
_add_pose120k_detector_split(
    "ycbv33_multidomain_physics_50000_pbr_val5k_balanced_pose120k",
    "ycbv33_multidomain_physics_50000",
    [44, 45, 46, 47, 48, 49],
    image_id_ranges={44: (0, 500), 47: (0, 500)},
    scene_image_sizes=MULTIDOMAIN_SCENE_SIZES,
)
_add_pose120k_detector_split(
    "ycbv33_independent_val10k_author7k",
    "ycbv33_independent_val10k_20261009",
    list(range(7)),
)
_add_pose120k_detector_split(
    "ycbv33_independent_val10k_lab3k",
    "ycbv33_independent_val10k_20261009",
    list(range(7, 10)),
)


def register_with_name_cfg(name, data_cfg=None):
    dprint("register dataset: {}".format(name))
    if name in SPLITS_YCBV_ORANGE_EXTRA_FRUIT_PBR:
        used_cfg = SPLITS_YCBV_ORANGE_EXTRA_FRUIT_PBR[name]
    else:
        assert data_cfg is not None, f"dataset name {name} is not registered"
        used_cfg = data_cfg
    DatasetCatalog.register(name, YCBVOrangeExtraFruitPBRDataset(used_cfg))
    MetadataCatalog.get(name).set(
        id="ycbv_orange_extra_fruit",
        ref_key=used_cfg["ref_key"],
        objs=used_cfg["objs"],
        eval_error_types=["ad", "rete", "proj"],
        evaluator_type="bop",
        **get_ycbv_orange_extra_fruit_metadata(obj_names=used_cfg["objs"]),
    )


def get_available_datasets():
    return list(SPLITS_YCBV_ORANGE_EXTRA_FRUIT_PBR.keys())
