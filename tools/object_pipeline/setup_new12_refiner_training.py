"""Prepare the BOP links and unified meshes for new-object refiner training."""

import argparse
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=ROOT
        / "datasets/BOP_DATASETS/ycbv_orange_extra_fruit_33_pose_safe_50000",
    )
    parser.add_argument(
        "--refiner-root",
        type=Path,
        default=ROOT / "third_party/gdrnpp_pose_refine",
    )
    parser.add_argument("--force-models", action="store_true")
    return parser.parse_args()


def replace_symlink(path, target):
    target = target.resolve()
    if path.is_symlink():
        if path.resolve() == target:
            return
        path.unlink()
    elif path.exists():
        raise FileExistsError(
            f"Refusing to replace a real path: {path}. Move it first."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, path, target_is_directory=True)


def main():
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    refiner_root = args.refiner_root.resolve()
    train_pbr = dataset_root / "train_pbr"
    if not train_pbr.is_dir():
        raise FileNotFoundError(train_pbr)

    target_dataset = refiner_root / "local_data/bop_datasets/ycbv_new12"
    target_models = target_dataset / "models"
    target_dataset.mkdir(parents=True, exist_ok=True)
    replace_symlink(target_dataset / "train_pbr", train_pbr)

    command = [
        str(ROOT / "tools/object_pipeline/prepare_iterative_refiner_models.py"),
        "--output-dir",
        str(target_models),
    ]
    if args.force_models:
        command.append("--force")
    subprocess.run(["python", *command], cwd=ROOT, check=True)

    print(f"Dataset link: {target_dataset / 'train_pbr'} -> {train_pbr}")
    print(f"Unified models: {target_models}")


if __name__ == "__main__":
    main()
