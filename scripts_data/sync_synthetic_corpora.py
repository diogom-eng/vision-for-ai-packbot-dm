#!/usr/bin/env python3
"""Copy selected BOP scenes over SSH, resuming at scene boundaries."""

import argparse
import json
import shlex
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/data/synthetic_corpora_manifest.json"
SCENE_METADATA = ("scene_camera.json", "scene_gt.json", "scene_gt_info.json", "scene_gt_coco.json")


def scene_complete(root, dataset_name, scene_id, scene_size, needs_xyz):
    scene = root / dataset_name / "train_pbr" / scene_id
    if not all((scene / name).is_file() for name in SCENE_METADATA):
        return False
    for subdir, extension in (("rgb", ".jpg"), ("depth", ".png")):
        folder = scene / subdir
        if not folder.is_dir() or sum(1 for path in folder.iterdir() if path.suffix == extension) != scene_size:
            return False
    for subdir in ("mask", "mask_visib"):
        folder = scene / subdir
        if not folder.is_dir() or not any(folder.iterdir()):
            return False
    if needs_xyz:
        xyz_scene = root / dataset_name / "train_pbr" / "xyz_crop" / scene_id
        if not xyz_scene.is_dir() or not any(xyz_scene.iterdir()):
            return False
    return True


def copy_scene(source_host, remote_root, target_root, paths):
    remote_command = "tar -C {} -chf - {}".format(
        shlex.quote(remote_root), " ".join(shlex.quote(path) for path in paths)
    )
    source = subprocess.Popen(["ssh", "-o", "BatchMode=yes", source_host, remote_command], stdout=subprocess.PIPE)
    try:
        destination = subprocess.Popen(["tar", "-C", str(target_root), "-xf", "-"], stdin=source.stdout)
        source.stdout.close()
        target_status = destination.wait()
        source_status = source.wait()
    finally:
        if source.poll() is None:
            source.kill()
            source.wait()
    if source_status or target_status:
        raise RuntimeError("SSH/tar transfer failed with statuses {} and {}".format(source_status, target_status))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-host", default="Bachman",
                        help="SSH alias configured outside Git")
    parser.add_argument("--remote-root", default="/workspace/projects/gdrnpp_bop2022/datasets/BOP_DATASETS")
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/BOP_DATASETS")
    parser.add_argument("--component", action="append", help="Component key. Repeat as needed.")
    parser.add_argument("--list", action="store_true", help="Show component keys and exit")
    parser.add_argument("--dry-run", action="store_true", help="Show the scene transfer plan without copying")
    args = parser.parse_args()

    with MANIFEST.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    components = manifest["components"]
    if args.list:
        for key, component in components.items():
            print("{}: {} images ({})".format(key, component["images"], component["dataset_name"]))
        return 0

    selected = args.component or list(components)
    for key in selected:
        if key not in components:
            parser.error("unknown component: {}".format(key))
    if not args.dry_run:
        args.data_root.mkdir(parents=True, exist_ok=True)

    scene_size = manifest["scene_size_images"]
    for key in selected:
        component = components[key]
        dataset_name = component["dataset_name"]
        for index in range(component["scenes"]):
            scene_id = "{:06d}".format(index)
            if scene_complete(args.data_root, dataset_name, scene_id, scene_size, component["xyz_crop"]):
                continue
            paths = ["{}/train_pbr/{}".format(dataset_name, scene_id)]
            if component["xyz_crop"]:
                paths.append("{}/train_pbr/xyz_crop/{}".format(dataset_name, scene_id))
            print("{} scene {} from {}".format(key, scene_id, args.source_host), flush=True)
            if not args.dry_run:
                copy_scene(args.source_host, args.remote_root, args.data_root, paths)
                if not scene_complete(args.data_root, dataset_name, scene_id, scene_size, component["xyz_crop"]):
                    raise RuntimeError("copied scene is incomplete: {} {}".format(key, scene_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
