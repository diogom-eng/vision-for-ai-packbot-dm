#!/usr/bin/env python3
"""Sanitize BOP scene JSON files when mask files are missing.

For each scene under <dataset_root>/train_pbr/<scene_id>, this script:
1) Reads scene_gt.json, scene_gt_info.json, scene_camera.json.
2) Finds image ids where any expected mask/mask_visib PNG is missing.
3) Removes those image ids from all three JSON files.
4) Writes sanitized files in-place (optionally with backups).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _dump_json(path: Path, data) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def _normalize_image_id_key(key: str) -> str:
    # BOP scene JSON keys are typically unpadded numeric strings (e.g. "421").
    return str(int(key))


def _find_bad_image_ids(scene_dir: Path) -> Tuple[Set[str], Dict[str, List[str]]]:
    gt_path = scene_dir / "scene_gt.json"
    mask_dir = scene_dir / "mask"
    mask_visib_dir = scene_dir / "mask_visib"

    gt_dict = _load_json(gt_path)
    bad_ids: Set[str] = set()
    reasons: Dict[str, List[str]] = {}

    for key, annos in gt_dict.items():
        im_id = int(key)
        missing: List[str] = []
        for anno_i, _ in enumerate(annos):
            stem = f"{im_id:06d}_{anno_i:06d}.png"
            p_mask = mask_dir / stem
            p_vis = mask_visib_dir / stem
            if not p_mask.exists():
                missing.append(str(p_mask))
            if not p_vis.exists():
                missing.append(str(p_vis))
        if missing:
            norm_key = _normalize_image_id_key(key)
            bad_ids.add(norm_key)
            reasons[norm_key] = missing

    return bad_ids, reasons


def _sanitize_dict(d: Dict, bad_ids: Set[str]) -> Dict:
    out = {}
    for key, value in d.items():
        norm_key = _normalize_image_id_key(key)
        if norm_key not in bad_ids:
            out[key] = value
    return out


def _backup(path: Path) -> None:
    bak = path.with_suffix(path.suffix + ".bak")
    if not bak.exists():
        bak.write_bytes(path.read_bytes())


def _iter_scene_dirs(dataset_root: Path) -> Iterable[Path]:
    train_pbr = dataset_root / "train_pbr"
    if not train_pbr.exists():
        return []
    return sorted(p for p in train_pbr.iterdir() if p.is_dir() and p.name.isdigit())


def sanitize_scene(scene_dir: Path, dry_run: bool, backup: bool) -> Tuple[int, int]:
    required = [
        scene_dir / "scene_gt.json",
        scene_dir / "scene_gt_info.json",
        scene_dir / "scene_camera.json",
        scene_dir / "mask",
        scene_dir / "mask_visib",
    ]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f"Missing required path: {p}")

    bad_ids, reasons = _find_bad_image_ids(scene_dir)
    if not bad_ids:
        print(f"[OK] {scene_dir.name}: no missing masks")
        return 0, 0

    gt = _load_json(scene_dir / "scene_gt.json")
    gi = _load_json(scene_dir / "scene_gt_info.json")
    cam = _load_json(scene_dir / "scene_camera.json")

    gt_new = _sanitize_dict(gt, bad_ids)
    gi_new = _sanitize_dict(gi, bad_ids)
    cam_new = _sanitize_dict(cam, bad_ids)

    removed = len(gt) - len(gt_new)
    print(f"[FIX] {scene_dir.name}: removing {removed} image ids with missing masks")
    for im_id in sorted(bad_ids, key=lambda x: int(x)):
        print(f"  - image {im_id}: missing {len(reasons[im_id])} files")

    if not dry_run:
        for path, data in [
            (scene_dir / "scene_gt.json", gt_new),
            (scene_dir / "scene_gt_info.json", gi_new),
            (scene_dir / "scene_camera.json", cam_new),
        ]:
            if backup:
                _backup(path)
            _dump_json(path, data)

    return removed, len(bad_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset_root",
        type=Path,
        help="Path to dataset root, e.g. datasets/BOP_DATASETS/ycbv",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Optional scene id (e.g. 000005). If omitted, scan all train_pbr scenes.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report only, do not write JSONs.")
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not create .bak files before writing (default creates backups).",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root
    if args.scene is not None:
        scene_dirs = [dataset_root / "train_pbr" / args.scene]
    else:
        scene_dirs = list(_iter_scene_dirs(dataset_root))

    if not scene_dirs:
        raise FileNotFoundError(f"No scenes found under {dataset_root / 'train_pbr'}")

    total_removed = 0
    total_bad = 0
    for scene_dir in scene_dirs:
        removed, bad = sanitize_scene(scene_dir, dry_run=args.dry_run, backup=not args.no_backup)
        total_removed += removed
        total_bad += bad

    mode = "DRY-RUN" if args.dry_run else "WRITE"
    print(f"[{mode}] Done. Removed {total_removed} image ids across {len(scene_dirs)} scene(s); bad ids: {total_bad}.")


if __name__ == "__main__":
    main()
