"""Preflight checks for RGB-D refiner fine-tuning on object IDs 22-33."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[2]
CUSTOM_IDS = tuple(range(22, 34))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refiner-root",
        type=Path,
        default=ROOT / "third_party/gdrnpp_pose_refine",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/media/diogo_martins/gdrnpp_data/refiner/ycbv_new12_rgbd"
        ),
    )
    return parser.parse_args()


def count_files(path):
    return sum(1 for item in path.iterdir() if item.is_file())


def main():
    args = parse_args()
    refiner_root = args.refiner_root.resolve()
    ds_root = refiner_root / "local_data/bop_datasets/ycbv_new12"
    split_root = ds_root / "train_pbr"
    models_root = ds_root / "models"
    errors = []

    modules = (
        "gin",
        "lietorch",
        "pytorch3d",
        "joblib",
        "pandas",
        "fastcore",
        "plyfile",
    )
    for module in modules:
        if importlib.util.find_spec(module) is None:
            errors.append(f"missing Python dependency: {module}")

    scenes = sorted(path for path in split_root.glob("[0-9]" * 6) if path.is_dir())
    if len(scenes) != 50:
        errors.append(f"expected 50 scenes, found {len(scenes)} in {split_root}")
    else:
        for scene in (scenes[0], scenes[44], scenes[45], scenes[-1]):
            for filename in ("scene_camera.json", "scene_gt.json", "scene_gt_info.json"):
                if not (scene / filename).is_file():
                    errors.append(f"missing file: {scene / filename}")
            for folder, expected in (("rgb", 1000), ("depth", 1000)):
                path = scene / folder
                if not path.is_dir() or count_files(path) != expected:
                    errors.append(f"expected {expected} files in {path}")
            if not (scene / "mask_visib").is_dir():
                errors.append(f"missing mask directory: {scene / 'mask_visib'}")

    info_path = models_root / "models_info.json"
    if not info_path.is_file():
        errors.append(f"missing file: {info_path}")
    else:
        model_info = json.loads(info_path.read_text())
        for obj_id in CUSTOM_IDS:
            stem = f"obj_{obj_id:06d}"
            if str(obj_id) not in model_info:
                errors.append(f"models_info is missing object {obj_id}")
            if not any((models_root / stem).with_suffix(ext).is_file() for ext in (".obj", ".ply")):
                errors.append(f"missing mesh: {stem}.obj/.ply")

    weights = refiner_root / "model_weights/refiner/ycbv_rgbd.pth"
    if not weights.is_file():
        errors.append(f"missing initialization checkpoint: {weights}")

    output_parent = args.output_dir.resolve().parent
    output_parent.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(output_parent).free / (1024**3)
    if free_gib < 20:
        errors.append(f"only {free_gib:.1f} GiB free at {output_parent}")

    print(f"dataset: {ds_root}")
    print(f"scenes: {len(scenes)} (train 0-44, validation 45-49)")
    print(f"custom object IDs: {CUSTOM_IDS}")
    print(f"output free space: {free_gib:.1f} GiB")

    if errors:
        print("\nPreflight failed:")
        for error in errors:
            print(f"- {error}")
        sys.exit(1)
    print("\nPreflight passed")


if __name__ == "__main__":
    main()
