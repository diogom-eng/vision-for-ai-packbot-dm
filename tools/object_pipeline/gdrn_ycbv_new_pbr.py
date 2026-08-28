"""GDRN class-aware registration for all non-YCBV custom objects (22-33)."""

import hashlib
import logging
import os
import os.path as osp
import sys
import time
from collections import OrderedDict
from types import SimpleNamespace

import mmcv
import numpy as np
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode
from tqdm import tqdm
from transforms3d.quaternions import mat2quat

CUR_DIR = osp.dirname(osp.abspath(__file__))
PROJ_ROOT = osp.normpath(osp.join(CUR_DIR, "../.."))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

import ref
from lib.pysixd import inout, misc
from lib.utils.mask_utils import binary_mask_to_rle
from lib.utils.utils import dprint, lazy_property
from core.base_data_loader import Base_DatasetFromList


def _install_safe_serialized_index_guard():
    if getattr(Base_DatasetFromList, "_safe_index_guard_installed", False):
        return

    original_get_sample_dict = Base_DatasetFromList._get_sample_dict

    def safe_get_sample_dict(self, idx):
        idx = int(idx)
        dataset_len = len(self)
        if dataset_len <= 0:
            raise IndexError("Cannot sample from an empty dataset")
        if idx < 0 or idx >= dataset_len:
            idx %= dataset_len
        return original_get_sample_dict(self, idx)

    Base_DatasetFromList._get_sample_dict = safe_get_sample_dict
    Base_DatasetFromList._safe_index_guard_installed = True


_install_safe_serialized_index_guard()

logger = logging.getLogger(__name__)
DATASETS_ROOT = osp.normpath(osp.join(PROJ_ROOT, "datasets"))

NEW_ID2OBJ = {
    22: "017_orange",
    23: "102_toothbrush",
    24: "103_toothpaste",
    25: "100_egg_carton",
    26: "100_half_egg_carton",
    27: "027_apple",
    28: "028_lemon",
    29: "029_strawberry",
    30: "030_pear",
    31: "031_peach",
    32: "032_plum",
    33: "033_golf_ball",
}
NEW_OBJ2ID = {name: obj_id for obj_id, name in NEW_ID2OBJ.items()}
ORANGE_IDS = {22}
EXTRA_IDS = {23, 24, 25, 26}
FRUIT_IDS = {27, 28, 29, 30, 31, 32, 33}


def _merge_models_info(*paths):
    merged = {}
    for path in paths:
        data = mmcv.load(path)
        merged.update(data)
    return merged


def _build_new_ref():
    orange_model_dir = osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models")
    extra_model_dir = osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models")
    fruit_model_dir = osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models")
    model_dirs = {
        22: orange_model_dir,
        23: extra_model_dir,
        24: extra_model_dir,
        25: extra_model_dir,
        26: extra_model_dir,
        27: fruit_model_dir,
        28: fruit_model_dir,
        29: fruit_model_dir,
        30: fruit_model_dir,
        31: fruit_model_dir,
        32: fruit_model_dir,
        33: fruit_model_dir,
    }

    models_info = _merge_models_info(
        osp.join(orange_model_dir, "models_info.json"),
        osp.join(extra_model_dir, "models_info.json"),
        osp.join(fruit_model_dir, "models_info.json"),
    )

    new_ref = SimpleNamespace()
    new_ref.dataset_root = osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000")
    new_ref.model_dir = None
    new_ref.model_eval_dir = None
    new_ref.vertex_scale = 1.0
    new_ref.id2obj = dict(NEW_ID2OBJ)
    new_ref.objects = list(NEW_ID2OBJ.values())
    new_ref.obj_num = len(new_ref.objects)
    new_ref.obj2id = dict(NEW_OBJ2ID)
    new_ref.model_paths_by_id = {
        obj_id: osp.join(model_dirs[obj_id], f"obj_{obj_id:06d}.ply")
        for obj_id in NEW_ID2OBJ
    }
    new_ref.model_paths = [osp.join(model_dirs[obj_id], f"obj_{obj_id:06d}.ply") for obj_id in NEW_ID2OBJ]
    new_ref.texture_paths = None
    new_ref.model_colors = [
        (220, 120, 20),
        (40, 180, 220),
        (220, 220, 240),
        (190, 150, 90),
        (210, 175, 110),
        (200, 40, 40),
        (220, 220, 80),
        (200, 40, 60),
        (170, 200, 90),
        (240, 170, 120),
        (120, 80, 160),
        (235, 235, 235),
    ]
    new_ref.diameters = np.array([models_info[str(obj_id)]["diameter"] / 1000.0 for obj_id in NEW_ID2OBJ], dtype=np.float32)
    new_ref.width = 640
    new_ref.height = 480
    new_ref.zNear = ref.ycbv.zNear
    new_ref.zFar = ref.ycbv.zFar
    new_ref.camera_matrix = ref.ycbv.camera_matrix

    def get_models_info():
        return dict(models_info)

    def get_fps_points():
        merged = {}
        for fps_path in (
            osp.join(orange_model_dir, "fps_points.pkl"),
            osp.join(extra_model_dir, "fps_points.pkl"),
            osp.join(fruit_model_dir, "fps_points.pkl"),
        ):
            assert osp.exists(fps_path), fps_path
            merged.update(mmcv.load(fps_path))
        return merged

    new_ref.get_models_info = get_models_info
    new_ref.get_fps_points = get_fps_points
    return new_ref


ref.ycbv_new = _build_new_ref()


class YCBVNewPBRDataset:
    def __init__(self, data_cfg):
        self.name = data_cfg["name"]
        self.data_cfg = data_cfg
        self.objs = data_cfg["objs"]
        self.dataset_root = data_cfg["dataset_root"]
        self.orange_models_root = data_cfg["orange_models_root"]
        self.extra_models_root = data_cfg["extra_models_root"]
        self.fruit_models_root = data_cfg["fruit_models_root"]
        self.xyz_root = data_cfg.get("xyz_root", osp.join(self.dataset_root, "xyz_crop"))
        self.scale_to_meter = data_cfg["scale_to_meter"]
        self.with_masks = data_cfg["with_masks"]
        self.with_depth = data_cfg["with_depth"]
        self.height = data_cfg["height"]
        self.width = data_cfg["width"]
        self.cache_dir = data_cfg.get("cache_dir", osp.join(PROJ_ROOT, ".cache"))
        self.use_cache = data_cfg.get("use_cache", True)
        self.num_to_load = data_cfg["num_to_load"]
        self.filter_invalid = data_cfg.get("filter_invalid", True)
        self.scene_ids = data_cfg.get("scene_ids", None)

        assert osp.exists(self.dataset_root), self.dataset_root
        self.cat_ids = [ref.ycbv_new.obj2id[obj_name] for obj_name in self.objs]
        self.cat2label = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}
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
        hashed_file_name = hashlib.md5(("".join([str(fn) for fn in self.objs]) + "dataset_dicts_{}_{}_{}_{}_{}".format(self.name, self.dataset_root, self.with_masks, self.with_depth, __name__)).encode("utf-8")).hexdigest()
        cache_path = osp.join(self.cache_dir, "dataset_dicts_{}_{}.pkl".format(self.name, hashed_file_name))

        if osp.exists(cache_path) and self.use_cache:
            logger.info("load cached dataset dicts from {}".format(cache_path))
            return mmcv.load(cache_path)

        t_start = time.perf_counter()
        logger.info("loading dataset dicts: {}".format(self.name))
        self.num_instances_without_valid_segmentation = 0
        self.num_instances_without_valid_box = 0
        dataset_dicts = []

        for scene in tqdm(self.scenes):
            scene_id = int(scene)
            scene_root = osp.join(self.dataset_root, scene)
            gt_dict = mmcv.load(osp.join(scene_root, "scene_gt.json"))
            gt_info_dict = mmcv.load(osp.join(scene_root, "scene_gt_info.json"))
            cam_dict = mmcv.load(osp.join(scene_root, "scene_camera.json"))

            for str_im_id in tqdm(gt_dict, postfix=f"{scene_id}"):
                int_im_id = int(str_im_id)
                rgb_path = osp.join(scene_root, "rgb/{:06d}.jpg").format(int_im_id)
                depth_path = osp.join(scene_root, "depth/{:06d}.png").format(int_im_id)
                assert osp.exists(rgb_path), rgb_path
                assert osp.exists(depth_path), depth_path

                K = np.array(cam_dict[str_im_id]["cam_K"], dtype=np.float32).reshape(3, 3)
                depth_factor = 1000.0 / cam_dict[str_im_id]["depth_scale"]
                record = {
                    "dataset_name": self.name,
                    "file_name": osp.relpath(rgb_path, PROJ_ROOT),
                    "depth_file": osp.relpath(depth_path, PROJ_ROOT),
                    "height": self.height,
                    "width": self.width,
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

                    mask_file = osp.join(scene_root, "mask/{:06d}_{:06d}.png").format(int_im_id, anno_i)
                    mask_visib_file = osp.join(scene_root, "mask_visib/{:06d}_{:06d}.png").format(int_im_id, anno_i)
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

                    insts.append(
                        {
                            "category_id": cur_label,
                            "bbox": bbox_visib,
                            "bbox_obj": bbox_obj,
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
                    )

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
        merged = {}
        for path in (
            osp.join(self.orange_models_root, "models_info.json"),
            osp.join(self.extra_models_root, "models_info.json"),
            osp.join(self.fruit_models_root, "models_info.json"),
        ):
            merged.update(mmcv.load(path))
        return merged

    def _model_dir_for_obj(self, obj_id):
        if obj_id in ORANGE_IDS:
            return self.orange_models_root
        if obj_id in EXTRA_IDS:
            return self.extra_models_root
        return self.fruit_models_root

    @lazy_property
    def models(self):
        models = []
        for obj_name in self.objs:
            obj_id = ref.ycbv_new.obj2id[obj_name]
            model_dir = self._model_dir_for_obj(obj_id)
            model = inout.load_ply(osp.join(model_dir, f"obj_{obj_id:06d}.ply"), vertex_scale=self.scale_to_meter)
            model["bbox3d_and_center"] = misc.get_bbox3d_and_center(model["pts"])
            models.append(model)
        return models

    def image_aspect_ratio(self):
        return self.width / self.height


def get_ycbv_new_metadata(obj_names):
    cur_sym_infos = {}
    loaded_models_info = ref.ycbv_new.get_models_info()
    for i, obj_name in enumerate(obj_names):
        obj_id = ref.ycbv_new.obj2id[obj_name]
        model_info = loaded_models_info[str(obj_id)]
        if "symmetries_discrete" in model_info or "symmetries_continuous" in model_info:
            sym_transforms = misc.get_symmetry_transformations(model_info, max_sym_disc_step=0.01)
            cur_sym_infos[i] = np.array([sym["R"] for sym in sym_transforms], dtype=np.float32)
        else:
            cur_sym_infos[i] = None
    return {"thing_classes": obj_names, "sym_infos": cur_sym_infos}


SPLITS_YCBV_NEW_PBR = dict(
    ycbv_new_12_pose_safe_50000_train_pbr=dict(
        name="ycbv_new_12_pose_safe_50000_train_pbr",
        objs=list(NEW_ID2OBJ.values()),
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000/train_pbr/xyz_crop"),
        scale_to_meter=1.0,
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_new",
    ),
    ycbv_new_12_realsense_physics_50000_train45k=dict(
        name="ycbv_new_12_realsense_physics_50000_train45k",
        objs=list(NEW_ID2OBJ.values()),
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr/xyz_crop"),
        scene_ids=list(range(45)),
        scale_to_meter=1.0,
        with_masks=True,
        with_depth=True,
        height=360,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_new",
    ),
    ycbv_new_12_realsense_physics_50000_val5k=dict(
        name="ycbv_new_12_realsense_physics_50000_val5k",
        objs=list(NEW_ID2OBJ.values()),
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr/xyz_crop"),
        scene_ids=list(range(45, 50)),
        scale_to_meter=1.0,
        with_masks=True,
        with_depth=True,
        height=360,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_new",
    ),
    ycbv_new_12_hybrid_physics_50000_train45k=dict(
        name="ycbv_new_12_hybrid_physics_50000_train45k",
        objs=list(NEW_ID2OBJ.values()),
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_hybrid_physics_50000/train_pbr"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_hybrid_physics_50000/train_pbr/xyz_crop"),
        scene_ids=list(range(45)),
        scale_to_meter=1.0,
        with_masks=True,
        with_depth=True,
        height=360,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_new",
    ),
    ycbv_new_12_hybrid_physics_50000_val5k=dict(
        name="ycbv_new_12_hybrid_physics_50000_val5k",
        objs=list(NEW_ID2OBJ.values()),
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_hybrid_physics_50000/train_pbr"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_hybrid_physics_50000/train_pbr/xyz_crop"),
        scene_ids=list(range(45, 50)),
        scale_to_meter=1.0,
        with_masks=True,
        with_depth=True,
        height=360,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_new",
    ),
    ycbv_new_12_hybrid_posecheck4_overfit=dict(
        name="ycbv_new_12_hybrid_posecheck4_overfit",
        objs=list(NEW_ID2OBJ.values()),
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_hybrid_lab_posecheck_4/train_pbr"),
        orange_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_centered/models"),
        extra_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects/models"),
        fruit_models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_fruit_objects/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv33_hybrid_lab_posecheck_4/train_pbr/xyz_crop"),
        scene_ids=[0],
        scale_to_meter=1.0,
        with_masks=True,
        with_depth=True,
        height=360,
        width=640,
        use_cache=False,
        num_to_load=4,
        filter_invalid=True,
        ref_key="ycbv_new",
    ),
)


def register_with_name_cfg(name, data_cfg=None):
    dprint("register dataset: {}".format(name))
    if name in SPLITS_YCBV_NEW_PBR:
        used_cfg = SPLITS_YCBV_NEW_PBR[name]
    else:
        assert data_cfg is not None, f"dataset name {name} is not registered"
        used_cfg = data_cfg
    DatasetCatalog.register(name, YCBVNewPBRDataset(used_cfg))
    MetadataCatalog.get(name).set(
        id="ycbv_new",
        ref_key=used_cfg["ref_key"],
        objs=used_cfg["objs"],
        eval_error_types=["ad", "rete", "proj"],
        evaluator_type="bop",
        **get_ycbv_new_metadata(obj_names=used_cfg["objs"]),
    )


def get_available_datasets():
    return list(SPLITS_YCBV_NEW_PBR.keys())
