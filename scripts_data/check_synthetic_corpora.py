#!/usr/bin/env python3
"""Validate the synthetic corpus manifest and optional local BOP components."""

import argparse
import json
from pathlib import Path


MANIFEST = Path(__file__).resolve().parents[1] / "docs/data/synthetic_corpora_manifest.json"
REQUIRED_SCENE_FILES = (
    "scene_camera.json",
    "scene_gt.json",
    "scene_gt_info.json",
    "scene_gt_coco.json",
)


def load_manifest(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def check_manifest(manifest):
    problems = []
    scene_size = manifest["scene_size_images"]
    components = manifest["components"]
    for key, component in components.items():
        if component["scenes"] * scene_size != component["images"]:
            problems.append("{}: scene count does not match image count".format(key))
    for name, corpus in manifest["corpora"].items():
        for split in ("train", "validation"):
            listed = corpus[split]
            unknown = set(listed) - set(components)
            if unknown:
                problems.append("{} {}: unknown components {}".format(name, split, sorted(unknown)))
            if sum(listed.values()) != corpus["{}_images".format(split)]:
                problems.append("{} {}: component counts do not sum to declared total".format(name, split))
        if name.startswith("pose_"):
            for key in set(corpus["train"]) | set(corpus["validation"]):
                if key in components and not components[key]["xyz_crop"]:
                    problems.append("{}: pose corpus uses component without XYZ crops: {}".format(name, key))
    return problems


def count_files(path, suffix):
    return sum(1 for child in path.iterdir() if child.is_file() and child.suffix == suffix)


def check_component(root, key, component, scene_size):
    problems = []
    dataset_root = root / component["dataset_name"] / "train_pbr"
    if not dataset_root.is_dir():
        return ["{}: missing {}".format(key, dataset_root)]
    expected_ids = {"{:06d}".format(index) for index in range(component["scenes"])}
    found_ids = {path.name for path in dataset_root.iterdir() if path.is_dir() and path.name.isdigit()}
    if found_ids != expected_ids:
        problems.append("{}: scene IDs differ from 0..{}".format(key, component["scenes"] - 1))
    for scene_id in sorted(expected_ids & found_ids):
        scene = dataset_root / scene_id
        for subdir, extension in (("rgb", ".jpg"), ("depth", ".png")):
            folder = scene / subdir
            count = count_files(folder, extension) if folder.is_dir() else 0
            if count != scene_size:
                problems.append("{} scene {}: {} has {} files, expected {}".format(
                    key, scene_id, subdir, count, scene_size
                ))
        for subdir in ("mask", "mask_visib"):
            folder = scene / subdir
            if not folder.is_dir() or count_files(folder, ".png") == 0:
                problems.append("{} scene {}: missing {} PNGs".format(key, scene_id, subdir))
        for filename in REQUIRED_SCENE_FILES:
            path = scene / filename
            if not path.is_file() or path.stat().st_size == 0:
                problems.append("{} scene {}: missing {}".format(key, scene_id, filename))
    if component["xyz_crop"]:
        for scene_id in sorted(expected_ids):
            xyz_scene = dataset_root / "xyz_crop" / scene_id
            if not xyz_scene.is_dir() or not any(xyz_scene.iterdir()):
                problems.append("{}: missing XYZ crops for scene {}".format(key, scene_id))
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--data-root", type=Path, default=Path("datasets/BOP_DATASETS"))
    parser.add_argument("--component", action="append", choices=None,
                        help="Component key to verify. Repeat for more than one.")
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    problems = check_manifest(manifest)
    if not args.manifest_only:
        selected = args.component or list(manifest["components"])
        for key in selected:
            if key not in manifest["components"]:
                parser.error("unknown component: {}".format(key))
            problems.extend(check_component(
                args.data_root, key, manifest["components"][key], manifest["scene_size_images"]
            ))
    if problems:
        for problem in problems:
            print("FAIL: {}".format(problem))
        return 1
    print("OK: manifest{} verified".format(" and selected datasets" if not args.manifest_only else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
