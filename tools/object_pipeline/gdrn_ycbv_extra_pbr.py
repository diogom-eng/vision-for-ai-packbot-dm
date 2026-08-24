"""GDRN single-object registrations for the four added YCBV-style objects."""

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
EXTRA_ID2OBJ = {
    23: "102_toothbrush",
    24: "103_toothpaste",
    25: "100_egg_carton",
    26: "100_half_egg_carton",
}
EXTRA_OBJ2ID = {name: obj_id for obj_id, name in EXTRA_ID2OBJ.items()}


def _build_extra_ref():
    dataset_root = osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects_lod")
    model_dir = osp.join(dataset_root, "models")
    extra_ref = SimpleNamespace()
    extra_ref.dataset_root = dataset_root
    extra_ref.model_dir = model_dir
    extra_ref.model_eval_dir = model_dir
    extra_ref.vertex_scale = 1.0
    extra_ref.id2obj = dict(EXTRA_ID2OBJ)
    extra_ref.objects = list(EXTRA_ID2OBJ.values())
    extra_ref.obj_num = len(extra_ref.objects)
    extra_ref.obj2id = dict(EXTRA_OBJ2ID)
    extra_ref.model_paths = [osp.join(model_dir, f"obj_{obj_id:06d}.ply") for obj_id in EXTRA_ID2OBJ]
    extra_ref.texture_paths = None
    extra_ref.model_colors = [(40, 180, 220), (220, 220, 240), (190, 150, 90), (210, 175, 110)]
    models_info = mmcv.load(osp.join(model_dir, "models_info.json"))
    extra_ref.diameters = np.array([models_info[str(obj_id)]["diameter"] / 1000.0 for obj_id in EXTRA_ID2OBJ], dtype=np.float32)
    extra_ref.width = 640
    extra_ref.height = 480
    extra_ref.zNear = ref.ycbv.zNear
    extra_ref.zFar = ref.ycbv.zFar
    extra_ref.camera_matrix = ref.ycbv.camera_matrix

    def get_models_info():
        return mmcv.load(osp.join(model_dir, "models_info.json"))

    def get_fps_points():
        fps_points_path = osp.join(model_dir, "fps_points.pkl")
        assert osp.exists(fps_points_path), fps_points_path
        return mmcv.load(fps_points_path)

    extra_ref.get_models_info = get_models_info
    extra_ref.get_fps_points = get_fps_points
    return extra_ref


ref.ycbv_extra = _build_extra_ref()


class YCBVExtraPBRDataset:
    def __init__(self, data_cfg):
        self.name = data_cfg["name"]
        self.data_cfg = data_cfg
        self.objs = data_cfg["objs"]
        self.dataset_root = data_cfg["dataset_root"]
        self.models_root = data_cfg["models_root"]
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

        assert osp.exists(self.dataset_root), self.dataset_root
        self.cat_ids = [ref.ycbv_extra.obj2id[obj_name] for obj_name in self.objs]
        self.cat2label = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}
        self.label2cat = {label: cat for cat, label in self.cat2label.items()}
        self.obj2label = OrderedDict((obj, obj_id) for obj_id, obj in enumerate(self.objs))
        self.scenes = sorted(
            scene
            for scene in os.listdir(self.dataset_root)
            if osp.isdir(osp.join(self.dataset_root, scene))
            and osp.exists(osp.join(self.dataset_root, scene, "scene_gt.json"))
        )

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

                    xyz_path = osp.join(self.xyz_root, f"{scene_id:06d}/{int_im_id:06d}_{anno_i:06d}-xyz.pkl")
                    inst = {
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
                        "xyz_path": xyz_path,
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
        models_info_path = osp.join(self.models_root, "models_info.json")
        assert osp.exists(models_info_path), models_info_path
        return mmcv.load(models_info_path)

    @lazy_property
    def models(self):
        models = []
        for obj_name in self.objs:
            obj_id = ref.ycbv_extra.obj2id[obj_name]
            model = inout.load_ply(
                osp.join(self.models_root, f"obj_{obj_id:06d}.ply"),
                vertex_scale=self.scale_to_meter,
            )
            model["bbox3d_and_center"] = misc.get_bbox3d_and_center(model["pts"])
            models.append(model)
        return models

    def image_aspect_ratio(self):
        return self.width / self.height


def get_ycbv_extra_metadata(obj_names):
    data_ref = ref.ycbv_extra
    cur_sym_infos = {}
    loaded_models_info = data_ref.get_models_info()
    for i, obj_name in enumerate(obj_names):
        obj_id = data_ref.obj2id[obj_name]
        model_info = loaded_models_info[str(obj_id)]
        if "symmetries_discrete" in model_info or "symmetries_continuous" in model_info:
            sym_transforms = misc.get_symmetry_transformations(model_info, max_sym_disc_step=0.01)
            cur_sym_infos[i] = np.array([sym["R"] for sym in sym_transforms], dtype=np.float32)
        else:
            cur_sym_infos[i] = None
    return {"thing_classes": obj_names, "sym_infos": cur_sym_infos}


SPLITS_YCBV_EXTRA_PBR = dict(
    ycbv_extra_102_toothbrush_lod_50000_train_pbr=dict(
        name="ycbv_extra_102_toothbrush_lod_50000_train_pbr",
        objs=["102_toothbrush"],
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_26_lod_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects_lod/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_26_lod_50000/train_pbr/xyz_crop"),
        scale_to_meter=1.0,
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_extra",
    ),
    ycbv_extra_103_toothpaste_lod_50000_train_pbr=dict(
        name="ycbv_extra_103_toothpaste_lod_50000_train_pbr",
        objs=["103_toothpaste"],
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_26_lod_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects_lod/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_26_lod_50000/train_pbr/xyz_crop"),
        scale_to_meter=1.0,
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_extra",
    ),
    ycbv_extra_100_egg_carton_lod_50000_train_pbr=dict(
        name="ycbv_extra_100_egg_carton_lod_50000_train_pbr",
        objs=["100_egg_carton"],
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_26_lod_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects_lod/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_26_lod_50000/train_pbr/xyz_crop"),
        scale_to_meter=1.0,
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_extra",
    ),
    ycbv_extra_100_half_egg_carton_lod_50000_train_pbr=dict(
        name="ycbv_extra_100_half_egg_carton_lod_50000_train_pbr",
        objs=["100_half_egg_carton"],
        dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_26_lod_50000/train_pbr"),
        models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_extra_objects_lod/models"),
        xyz_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/ycbv_orange_extra_26_lod_50000/train_pbr/xyz_crop"),
        scale_to_meter=1.0,
        with_masks=True,
        with_depth=True,
        height=480,
        width=640,
        use_cache=True,
        num_to_load=-1,
        filter_invalid=True,
        ref_key="ycbv_extra",
    )
)


def register_with_name_cfg(name, data_cfg=None):
    dprint("register dataset: {}".format(name))
    if name in SPLITS_YCBV_EXTRA_PBR:
        used_cfg = SPLITS_YCBV_EXTRA_PBR[name]
    else:
        assert data_cfg is not None, f"dataset name {name} is not registered"
        used_cfg = data_cfg
    DatasetCatalog.register(name, YCBVExtraPBRDataset(used_cfg))
    MetadataCatalog.get(name).set(
        id="ycbv_extra",
        ref_key=used_cfg["ref_key"],
        objs=used_cfg["objs"],
        eval_error_types=["ad", "rete", "proj"],
        evaluator_type="bop",
        **get_ycbv_extra_metadata(obj_names=used_cfg["objs"]),
    )


def get_available_datasets():
    return list(SPLITS_YCBV_EXTRA_PBR.keys())
