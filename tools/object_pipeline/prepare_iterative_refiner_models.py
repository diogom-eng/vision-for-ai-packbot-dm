"""Prepare a unified, textured 1-33 model set for the RGB-D pose refiner."""

import argparse
import json
import os
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "third_party/gdrnpp_pose_refine/local_data/bop_datasets/ycbv_all33/models",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def copy_file(source, target, force=False, replacements=None):
    if target.exists() and not force:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if replacements:
        text = source.read_text()
        for old, new in replacements.items():
            text = text.replace(old, new)
        target.write_text(text)
    else:
        shutil.copy2(source, target)


def copy_obj_bundle(source_dir, obj_id, output_dir, source_id=None, force=False):
    source_id = obj_id if source_id is None else source_id
    source_stem = f"obj_{source_id:06d}"
    target_stem = f"obj_{obj_id:06d}"
    obj_source = source_dir / f"{source_stem}.obj"
    mtl_source = source_dir / f"{source_stem}.mtl"
    if not obj_source.exists() or not mtl_source.exists():
        raise FileNotFoundError(f"Missing OBJ/MTL bundle for object {obj_id}: {source_dir}")

    replacements = {source_stem: target_stem}
    copy_file(
        obj_source,
        output_dir / f"{target_stem}.obj",
        force,
        replacements=replacements,
    )
    copy_file(
        mtl_source,
        output_dir / f"{target_stem}.mtl",
        force,
        replacements=replacements,
    )

    texture_candidates = sorted(source_dir.glob(f"{source_stem}.*"))
    texture_candidates = [
        path
        for path in texture_candidates
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]
    if not texture_candidates:
        raise FileNotFoundError(f"Missing texture for object {obj_id}: {source_dir}")
    texture_source = texture_candidates[0]
    copy_file(
        texture_source,
        output_dir / f"{target_stem}{texture_source.suffix.lower()}",
        force,
    )


def load_info(path):
    with path.open() as handle:
        return json.load(handle)


def main():
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ycbv_dir = ROOT / "datasets/BOP_DATASETS/ycbv/models"
    orange_dir = ROOT / "datasets/BOP_DATASETS/ycb_custom_centered/models"
    orange_info_dir = ROOT / "datasets/BOP_DATASETS/ycbv_orange_centered/models"
    extra_dir = ROOT / "datasets/BOP_DATASETS/ycbv_extra_objects_textured_lod/models"
    extra_info_dir = ROOT / "datasets/BOP_DATASETS/ycbv_extra_objects/models"
    fruit_dir = ROOT / "datasets/BOP_DATASETS/ycbv_fruit_objects_textured/models"
    fruit_info_dir = ROOT / "datasets/BOP_DATASETS/ycbv_fruit_objects/models"

    for obj_id in range(1, 22):
        source = ycbv_dir / f"obj_{obj_id:06d}.ply"
        if not source.exists():
            raise FileNotFoundError(source)
        copy_file(source, output_dir / source.name, args.force)

    copy_obj_bundle(
        orange_dir,
        obj_id=22,
        source_id=17,
        output_dir=output_dir,
        force=args.force,
    )
    for obj_id in range(23, 27):
        copy_obj_bundle(extra_dir, obj_id, output_dir, force=args.force)
    for obj_id in range(27, 34):
        copy_obj_bundle(fruit_dir, obj_id, output_dir, force=args.force)

    models_info = {}
    for info_path in (
        ycbv_dir / "models_info.json",
        orange_info_dir / "models_info.json",
        extra_info_dir / "models_info.json",
        fruit_info_dir / "models_info.json",
    ):
        models_info.update(load_info(info_path))
    expected_ids = {str(obj_id) for obj_id in range(1, 34)}
    if set(models_info) != expected_ids:
        missing = sorted(expected_ids - set(models_info), key=int)
        raise ValueError(f"models_info.json is missing IDs: {missing}")

    (output_dir / "models_info.json").write_text(
        json.dumps(models_info, indent=2, sort_keys=True) + "\n"
    )
    scales = {
        str(obj_id): (0.001 if obj_id <= 21 else 1.0)
        for obj_id in range(1, 34)
    }
    (output_dir / "model_scales.json").write_text(
        json.dumps(scales, indent=2, sort_keys=True) + "\n"
    )

    model_stems = {
        path.stem
        for path in output_dir.glob("obj_*.*")
        if path.suffix.lower() in {".ply", ".obj"}
    }
    expected_stems = {f"obj_{obj_id:06d}" for obj_id in range(1, 34)}
    if model_stems != expected_stems:
        missing = sorted(expected_stems - model_stems)
        extra = sorted(model_stems - expected_stems)
        raise RuntimeError(f"Invalid model set. Missing={missing}, extra={extra}")

    print(f"Prepared {len(model_stems)} models in: {output_dir}")
    print("Model units: IDs 1-21 mm -> scale 0.001; IDs 22-33 already in metres.")


if __name__ == "__main__":
    main()
