#!/usr/bin/env python3
"""Compare GDRN checkpoints with pose metrics on a fixed PBR scene subset.

MSSD/MSPD use a deterministic 2600-vertex cloud per object and the same ten
recall thresholds as the refiner: 5--50% of object diameter for MSSD and
5--50 pixels for MSPD. The configured models_info files contain no explicit
symmetry transforms for objects 22--33, so the available identity symmetry is
used for every object.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import mmcv
import numpy as np
import torch
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode
from mmcv import Config
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

from core.gdrn_modeling.datasets.data_loader import build_gdrn_test_loader
from core.gdrn_modeling.datasets.dataset_factory import register_datasets_in_cfg
from core.gdrn_modeling.engine.engine_utils import batch_data
from core.gdrn_modeling.engine.gdrn_evaluator import get_pnp_ransac_pose
from core.gdrn_modeling.models import GDRN_double_mask
from core.utils.my_checkpoint import MyCheckpointer
from lib.pysixd import inout


LOGGER = logging.getLogger("evaluate_gdrn_checkpoints")
OBJECT_IDS = tuple(range(22, 34))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenes", default="45,46,47,48,49")
    parser.add_argument(
        "--dataset-source",
        choices=("train", "test"),
        default="train",
        help="Build the fixed subset from cfg.DATASETS.TRAIN[0] or TEST[0].",
    )
    parser.add_argument("--batch-images", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Inference and metric device. CPU is useful while the render queue owns the GPU.",
    )
    parser.add_argument(
        "--bbox-type",
        choices=("gt", "amodal_clip"),
        default="amodal_clip",
        help="GT uses the visible BOP box; amodal_clip matches MODEL.BBOX_TYPE=AMODAL_CLIP.",
    )
    parser.add_argument(
        "--use-pnp",
        action="store_true",
        help="Evaluate the RANSAC-PnP pose used by the detector/video demo instead of the direct pose head.",
    )
    parser.add_argument("--max-images", type=int, default=0, help="Optional smoke-test limit; 0 uses all images.")
    parser.add_argument(
        "--min-visib-fract",
        type=float,
        default=0.0,
        help="Only evaluate instances at or above this visible fraction (training used 0.3).",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="*",
        help="Checkpoint basenames. Defaults to retained model_N checkpoints.",
    )
    return parser.parse_args()


def resize_pointcloud(points: np.ndarray, size: int = 2600) -> np.ndarray:
    indices = np.arange(len(points))
    np.random.default_rng(0).shuffle(indices)
    indices = np.tile(indices, int(np.ceil(size / len(points))))[:size]
    return points[indices].astype(np.float32)


def model_path(obj_id: int) -> Path:
    if obj_id == 22:
        root = REPO_ROOT / "datasets/BOP_DATASETS/ycbv_orange_centered/models"
    elif obj_id <= 26:
        root = REPO_ROOT / "datasets/BOP_DATASETS/ycbv_extra_objects/models"
    else:
        root = REPO_ROOT / "datasets/BOP_DATASETS/ycbv_fruit_objects/models"
    return root / f"obj_{obj_id:06d}.ply"


def models_info() -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for root in (
        REPO_ROOT / "datasets/BOP_DATASETS/ycbv_orange_centered/models",
        REPO_ROOT / "datasets/BOP_DATASETS/ycbv_extra_objects/models",
        REPO_ROOT / "datasets/BOP_DATASETS/ycbv_fruit_objects/models",
    ):
        merged.update(json.loads((root / "models_info.json").read_text()))
    return merged


def checkpoint_paths(args: argparse.Namespace) -> list[Path]:
    if args.checkpoints:
        paths = [args.checkpoint_dir / name for name in args.checkpoints]
    else:
        paths = sorted(args.checkpoint_dir.glob("model_[0-9]*.pth"))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints: {missing}")
    return paths


def register_validation_subset(
    cfg: Config,
    source_name: str,
    scene_ids: set[int],
    max_images: int,
    min_visib_fract: float,
) -> tuple[str, list[dict]]:
    register_datasets_in_cfg(cfg)
    all_records = DatasetCatalog.get(source_name)
    records = [
        record
        for record in all_records
        if int(record["scene_im_id"].split("/")[0]) in scene_ids
    ]
    records.sort(key=lambda record: tuple(map(int, record["scene_im_id"].split("/"))))
    if max_images > 0:
        records = records[:max_images]
    if min_visib_fract > 0:
        records = [
            {
                **record,
                "annotations": [
                    annotation
                    for annotation in record["annotations"]
                    if float(annotation.get("visib_fract", 1.0)) >= min_visib_fract
                ],
            }
            for record in records
        ]
        records = [record for record in records if record["annotations"]]
    for record in records:
        for annotation in record["annotations"]:
            x1, y1, x2, y2 = BoxMode.convert(
                annotation["bbox_obj"], annotation["bbox_mode"], BoxMode.XYXY_ABS
            )
            clipped_xyxy = [
                max(float(x1), 0.0),
                max(float(y1), 0.0),
                min(float(x2), float(record["width"])),
                min(float(y2), float(record["height"])),
            ]
            annotation["bbox_amodal_clip"] = BoxMode.convert(
                clipped_xyxy, BoxMode.XYXY_ABS, annotation["bbox_mode"]
            )
    val_name = f"{source_name}_checkpoint_eval_scenes_{'_'.join(map(str, sorted(scene_ids)))}"
    if max_images > 0:
        val_name += f"_first_{max_images}"
    if min_visib_fract > 0:
        val_name += f"_visib_{min_visib_fract:g}"
    if val_name not in DatasetCatalog.list():
        DatasetCatalog.register(val_name, lambda records=records: records)
    train_meta = MetadataCatalog.get(source_name)
    MetadataCatalog.get(val_name).set(**{
        key: value for key, value in train_meta.as_dict().items() if key != "name"
    })
    cfg.DATASETS.TEST = (val_name,)
    return val_name, records


def build_gt_lookup(records: list[dict]) -> dict[tuple[str, int], tuple[dict, np.ndarray]]:
    lookup = {}
    for record in records:
        for inst_id, annotation in enumerate(record["annotations"]):
            lookup[(record["file_name"], inst_id)] = (annotation, record["cam"])
    return lookup


def empty_stats() -> dict[str, float]:
    return defaultdict(float)


def update_stats(
    stats: dict[int, dict[str, float]],
    labels: torch.Tensor,
    rotations: torch.Tensor,
    translations: torch.Tensor,
    gt_rotations: torch.Tensor,
    gt_translations: torch.Tensor,
    cameras: torch.Tensor,
    pointclouds: torch.Tensor,
    diameters: torch.Tensor,
) -> None:
    device = pointclouds.device
    labels = labels.to(device)
    rotations = rotations.to(device)
    translations = translations.to(device)
    gt_rotations = gt_rotations.to(device)
    gt_translations = gt_translations.to(device)
    cameras = cameras.to(device)
    diameters = diameters.to(device)
    batch_points = pointclouds[labels]
    estimated = torch.bmm(batch_points, rotations.transpose(1, 2)) + translations[:, None, :]
    target = torch.bmm(batch_points, gt_rotations.transpose(1, 2)) + gt_translations[:, None, :]
    distances = torch.linalg.vector_norm(estimated - target, dim=2)
    mssd = distances.max(dim=1).values
    add = distances.mean(dim=1)

    estimated_projected = torch.bmm(estimated, cameras.transpose(1, 2))
    target_projected = torch.bmm(target, cameras.transpose(1, 2))
    estimated_projected = estimated_projected[:, :, :2] / estimated_projected[:, :, 2:3]
    target_projected = target_projected[:, :, :2] / target_projected[:, :, 2:3]
    mspd = torch.linalg.vector_norm(estimated_projected - target_projected, dim=2).max(dim=1).values

    relative = torch.bmm(rotations, gt_rotations.transpose(1, 2))
    cosine = ((relative.diagonal(dim1=1, dim2=2).sum(dim=1) - 1.0) / 2.0).clamp(-1.0, 1.0)
    rotation_degrees = torch.rad2deg(torch.acos(cosine))
    translation_cm = torch.linalg.vector_norm(translations - gt_translations, dim=1) * 100.0

    mssd_thresholds = diameters[labels, None] * torch.linspace(0.05, 0.5, 10, device=labels.device)
    mspd_thresholds = torch.linspace(5.0, 50.0, 10, device=labels.device)
    mssd_recall = (mssd[:, None] < mssd_thresholds).float().mean(dim=1)
    mspd_recall = (mspd[:, None] < mspd_thresholds).float().mean(dim=1)
    add_10d = (add < diameters[labels] * 0.1).float()

    values = {
        "mssd_recall": mssd_recall,
        "mspd_recall": mspd_recall,
        "mssd_error_m": mssd,
        "mspd_error_px": mspd,
        "add_error_m": add,
        "add_0.1d": add_10d,
        "rotation_error_deg": rotation_degrees,
        "translation_error_cm": translation_cm,
    }
    labels_cpu = labels.detach().cpu().tolist()
    values_cpu = {key: value.detach().cpu().tolist() for key, value in values.items()}
    for index, label in enumerate(labels_cpu):
        obj_id = OBJECT_IDS[label]
        stats[obj_id]["count"] += 1
        for key in values:
            stats[obj_id][key] += float(values_cpu[key][index])


def summarize(stats: dict[int, dict[str, float]]) -> dict:
    per_object = {}
    totals = empty_stats()
    for obj_id in OBJECT_IDS:
        item = stats[obj_id]
        count = int(item["count"])
        if count == 0:
            continue
        averages = {key: value / count for key, value in item.items() if key != "count"}
        per_object[str(obj_id)] = {"count": count, **averages}
        totals["count"] += count
        for key, average in averages.items():
            totals[key] += average * count
    total_count = int(totals["count"])
    micro = {key: value / total_count for key, value in totals.items() if key != "count"}
    macro = {
        key: float(np.mean([item[key] for item in per_object.values()]))
        for key in next(iter(per_object.values()))
        if key != "count"
    }
    return {"count": total_count, "micro_average": micro, "macro_average": macro, "per_object": per_object}


def save_results(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.config = args.config.resolve()
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scene_ids = {int(value) for value in args.scenes.split(",")}
    paths = checkpoint_paths(args)

    cfg = Config.fromfile(args.config)
    device = torch.device(args.device)
    cfg.MODEL.DEVICE = args.device
    cfg.DATALOADER.NUM_WORKERS = args.workers
    cfg.DATALOADER.PERSISTENT_WORKERS = args.workers > 0
    optimizer_cfg = cfg.SOLVER.OPTIMIZER_CFG
    if optimizer_cfg:
        cfg.SOLVER.OPTIMIZER_NAME = optimizer_cfg["type"]
        cfg.SOLVER.BASE_LR = optimizer_cfg["lr"]
        cfg.SOLVER.MOMENTUM = optimizer_cfg.get("momentum", 0.9)
        cfg.SOLVER.WEIGHT_DECAY = optimizer_cfg.get("weight_decay", 1e-4)
    cfg.MODEL.POSE_NET.BACKBONE.INIT_CFG.pretrained = False
    cfg.MODEL.WEIGHTS = str(paths[0])
    cfg.TEST.TEST_BBOX_TYPE = args.bbox_type
    cfg.TEST.USE_PNP = args.use_pnp
    source_names = cfg.DATASETS.TRAIN if args.dataset_source == "train" else cfg.DATASETS.TEST
    if not source_names:
        raise ValueError(f"cfg.DATASETS.{args.dataset_source.upper()} is empty")
    source_name = source_names[0]
    val_name, records = register_validation_subset(
        cfg, source_name, scene_ids, args.max_images, args.min_visib_fract
    )
    gt_lookup = build_gt_lookup(records)
    LOGGER.info("Evaluation dataset %s: %d images, %d object instances", val_name, len(records), len(gt_lookup))

    info = models_info()
    pointclouds = torch.as_tensor(
        np.stack(
            [
                resize_pointcloud(
                    inout.load_ply(str(model_path(obj_id)), vertex_scale=1.0)["pts"]
                )
                for obj_id in OBJECT_IDS
            ]
        ),
        device=device,
    )
    diameters = torch.as_tensor(
        [info[str(obj_id)]["diameter"] / 1000.0 for obj_id in OBJECT_IDS],
        dtype=torch.float32,
        device=device,
    )

    model, _ = GDRN_double_mask.build_model_optimizer(cfg, is_test=True)
    model.eval()
    loader = build_gdrn_test_loader(
        cfg,
        val_name,
        train_objs=MetadataCatalog.get(cfg.DATASETS.TRAIN[0]).objs,
        batch_size=args.batch_images,
        pin_memory=args.device == "cuda",
    )

    output_path = args.output_dir / "gdrn_checkpoint_metrics.json"
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(args.config),
        "checkpoint_dir": str(args.checkpoint_dir),
        "dataset": val_name,
        "dataset_source": args.dataset_source,
        "scene_ids": sorted(scene_ids),
        "images": len(records),
        "instances": len(gt_lookup),
        "metric_protocol": {
            "boxes": (
                "ground-truth amodal boxes clipped to the image, matching MODEL.BBOX_TYPE=AMODAL_CLIP"
                if args.bbox_type == "amodal_clip"
                else "ground-truth visible BOP boxes (the previous val5k inference protocol)"
            ),
            "device": args.device,
            "pose_source": (
                "RANSAC-PnP from predicted XYZ correspondences"
                if args.use_pnp
                else "direct GDRN rotation/centroid/depth head"
            ),
            "minimum_visible_fraction": args.min_visib_fract,
            "pointcloud_vertices": 2600,
            "pointcloud_sampling": "deterministic seed-0 vertex sampling, matching refiner protocol",
            "mssd_recall_thresholds": "0.05D to 0.50D in 0.05D increments",
            "mspd_recall_thresholds_px": "5 to 50 pixels in 5-pixel increments",
            "symmetries": "identity; models_info has no explicit symmetry transforms for objects 22-33",
        },
        "selection_metric": "macro_average mean(MSSD recall, MSPD recall)",
        "results": [],
    }

    for checkpoint_index, checkpoint in enumerate(paths, 1):
        LOGGER.info("[%d/%d] Loading %s", checkpoint_index, len(paths), checkpoint)
        MyCheckpointer(model, save_dir=str(args.output_dir), prefix_to_remove="_module.").resume_or_load(
            str(checkpoint), resume=False
        )
        model.eval()
        stats = {obj_id: empty_stats() for obj_id in OBJECT_IDS}
        bop_rows = []

        with torch.inference_mode():
            for inputs in tqdm(loader, desc=checkpoint.stem):
                batch = batch_data(cfg, inputs, device=args.device, phase="test")
                outputs = model(
                    batch["roi_img"],
                    roi_classes=batch["roi_cls"],
                    roi_cams=batch["roi_cam"],
                    roi_whs=batch["roi_wh"],
                    roi_centers=batch["roi_center"],
                    resize_ratios=batch["resize_ratio"],
                    roi_coord_2d=batch.get("roi_coord_2d"),
                    roi_coord_2d_rel=batch.get("roi_coord_2d_rel"),
                    roi_extents=batch.get("roi_extent"),
                )
                if args.use_pnp:
                    pnp_rotations = []
                    pnp_translations = []
                    output_index = -1
                    for image in inputs:
                        for instance_index in range(len(image["roi_img"])):
                            output_index += 1
                            pose = get_pnp_ransac_pose(
                                cfg, image, outputs, instance_index, output_index
                            )
                            pnp_rotations.append(pose[:3, :3])
                            pnp_translations.append(pose[:3, 3])
                    predicted_rotations = torch.as_tensor(
                        np.stack(pnp_rotations), dtype=torch.float32, device=device
                    )
                    predicted_translations = torch.as_tensor(
                        np.stack(pnp_translations), dtype=torch.float32, device=device
                    )
                else:
                    predicted_rotations = outputs["rot"]
                    predicted_translations = outputs["trans"]
                gt_annotations = []
                gt_cameras = []
                for image in inputs:
                    for file_name, inst_id in zip(image["file_name"], image["inst_id"].tolist()):
                        annotation, camera = gt_lookup[(file_name, int(inst_id))]
                        gt_annotations.append(annotation)
                        gt_cameras.append(camera)
                gt_rotations = torch.as_tensor(
                    np.stack([annotation["pose"][:, :3] for annotation in gt_annotations]),
                    dtype=torch.float32,
                    device=device,
                )
                gt_translations = torch.as_tensor(
                    np.stack([annotation["trans"] for annotation in gt_annotations]),
                    dtype=torch.float32,
                    device=device,
                )
                cameras = torch.as_tensor(np.stack(gt_cameras), dtype=torch.float32, device=device)
                prediction_index = 0
                rotations_cpu = predicted_rotations.detach().cpu().numpy()
                translations_cpu = predicted_translations.detach().cpu().numpy()
                for image in inputs:
                    for scene_im_id, roi_label in zip(image["scene_im_id"], image["roi_cls"].tolist()):
                        scene_id, image_id = map(int, scene_im_id.split("/"))
                        bop_rows.append(
                            {
                                "scene_id": scene_id,
                                "im_id": image_id,
                                "obj_id": OBJECT_IDS[int(roi_label)],
                                "score": 1.0,
                                "R": " ".join(map(str, rotations_cpu[prediction_index].reshape(-1))),
                                "t": " ".join(map(str, translations_cpu[prediction_index].reshape(-1) * 1000.0)),
                                "time": 0.0,
                            }
                        )
                        prediction_index += 1
                if sum(item["count"] for item in stats.values()) == 0:
                    LOGGER.info(
                        "%s first ROI: class=%d predicted_t=%s ground_truth_t=%s",
                        checkpoint.name,
                        int(batch["roi_cls"][0]),
                        predicted_translations[0].detach().cpu().tolist(),
                        gt_translations[0].detach().cpu().tolist(),
                    )
                update_stats(
                    stats,
                    batch["roi_cls"],
                    predicted_rotations,
                    predicted_translations,
                    gt_rotations,
                    gt_translations,
                    cameras,
                    pointclouds,
                    diameters,
                )

        summary = summarize(stats)
        csv_path = args.output_dir / f"{checkpoint.stem}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=("scene_id", "im_id", "obj_id", "score", "R", "t", "time")
            )
            writer.writeheader()
            writer.writerows(bop_rows)
        macro = summary["macro_average"]
        selection_score = 0.5 * (macro["mssd_recall"] + macro["mspd_recall"])
        payload["results"].append(
            {
                "checkpoint": str(checkpoint),
                "bop_csv": str(csv_path),
                "selection_score": selection_score,
                **summary,
            }
        )
        save_results(output_path, payload)
        LOGGER.info(
            "%s: MSSD=%.6f MSPD=%.6f mean=%.6f ADD-0.1d=%.6f",
            checkpoint.name,
            macro["mssd_recall"],
            macro["mspd_recall"],
            selection_score,
            macro["add_0.1d"],
        )

    payload["best"] = max(payload["results"], key=lambda item: item["selection_score"])
    save_results(output_path, payload)
    LOGGER.info("Results: %s", output_path)
    LOGGER.info("Best checkpoint: %s", payload["best"]["checkpoint"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
