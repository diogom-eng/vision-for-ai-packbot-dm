#!/usr/bin/env python3
"""Create a reproducible manifest for the current detection and pose pipeline."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path


DEFAULT_ARTIFACTS = (
    "output/checkpoints/yolox_33/model_final.pth",
    "output/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_authors40e/model_final.pth",
    "configs/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_authors40e.py",
    "tools/object_pipeline/gdrn_ycbv_new_pbr.py",
    "my_test_scene/run_bag_yolox_33_classaware_pose_hulls.py",
)


def sha256(path: Path, block_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def git_value(root: Path, *args: str) -> str | None:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="pre_physics_scene_matched_20260820")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-root", type=Path, default=Path("output/baselines"))
    parser.add_argument("--artifact", action="append", default=[])
    parser.add_argument("--copy-small-files", action="store_true")
    parser.add_argument("--small-file-limit-mib", type=float, default=16.0)
    args = parser.parse_args()

    root = args.root.resolve()
    output_dir = (root / args.output_root / args.name).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    artifact_names = list(DEFAULT_ARTIFACTS) + list(args.artifact)
    entries = []
    for relative_name in dict.fromkeys(artifact_names):
        path = (root / relative_name).resolve()
        entry = {"path": os.path.relpath(path, root), "exists": path.is_file()}
        if path.is_file():
            entry.update({"size_bytes": path.stat().st_size, "sha256": sha256(path)})
            if args.copy_small_files and path.stat().st_size <= args.small_file_limit_mib * 1024 * 1024:
                destination = output_dir / "files" / entry["path"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                entry["snapshot_path"] = os.path.relpath(destination, root)
        entries.append(entry)

    manifest = {
        "schema_version": 1,
        "name": args.name,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "repository_root": str(root),
        "git_commit": git_value(root, "rev-parse", "HEAD"),
        "git_branch": git_value(root, "branch", "--show-current"),
        "git_dirty": bool(git_value(root, "status", "--porcelain")),
        "artifacts": entries,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote baseline manifest: {manifest_path}")
    for entry in entries:
        state = entry.get("sha256", "MISSING")
        print(f"  {entry['path']}: {state}")


if __name__ == "__main__":
    main()
