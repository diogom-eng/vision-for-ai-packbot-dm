#!/usr/bin/env python3
"""Check raw assets for adding new objects to the BOP/GDRN pipeline."""

import argparse
from pathlib import Path
import numpy as np


def parse_obj(path):
    stats = {
        "vertices": [],
        "faces": 0,
        "uvs": 0,
        "normals": 0,
        "mtllib": [],
        "usemtl": [],
        "objects": [],
        "groups": [],
    }
    with open(path, errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        stats["vertices"].append([float(parts[1]), float(parts[2]), float(parts[3])])
                    except ValueError:
                        pass
            elif line.startswith("vt "):
                stats["uvs"] += 1
            elif line.startswith("vn "):
                stats["normals"] += 1
            elif line.startswith("f "):
                stats["faces"] += 1
            elif line.startswith("mtllib "):
                stats["mtllib"].append(line.strip().split(" ", 1)[1])
            elif line.startswith("usemtl "):
                mat = line.strip().split(" ", 1)[1]
                if mat not in stats["usemtl"]:
                    stats["usemtl"].append(mat)
            elif line.startswith("o "):
                stats["objects"].append(line.strip().split(" ", 1)[1])
            elif line.startswith("g "):
                stats["groups"].append(line.strip().split(" ", 1)[1])
    stats["vertices"] = np.asarray(stats["vertices"], dtype=np.float64)
    return stats


def analyze_obj(path, materials_dir):
    stats = parse_obj(path)
    verts = stats["vertices"]
    print("\n" + "=" * 88)
    print(f"OBJ: {path.name}")
    print(f"path: {path}")
    print(f"vertices: {len(verts)}")
    print(f"faces: {stats['faces']}")
    print(f"uvs: {stats['uvs']}")
    print(f"normals: {stats['normals']}")
    print(f"mtllib: {stats['mtllib'] or 'NONE'}")
    print(f"usemtl: {stats['usemtl'] or 'NONE'}")
    print(f"objects: {stats['objects'] or 'NONE'}")
    print(f"groups: {stats['groups'] or 'NONE'}")

    if len(verts) == 0:
        print("ERROR: no vertices found")
        return

    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    extent = mx - mn
    bbox_center = (mn + mx) / 2.0
    mean_center = verts.mean(axis=0)
    print(f"min xyz: {mn}")
    print(f"max xyz: {mx}")
    print(f"extent xyz: {extent}")
    print(f"bbox center: {bbox_center}, norm={np.linalg.norm(bbox_center):.6f}")
    print(f"vertex mean: {mean_center}, norm={np.linalg.norm(mean_center):.6f}")

    if extent.max() > 2.0:
        print("WARN: object is probably not in meters; may be centimeters or another unit.")
    if np.linalg.norm(bbox_center) > 0.02:
        print("WARN: origin is far from bbox center; recentering is probably needed for pose training.")
    if stats["uvs"] == 0:
        print("WARN: no UV coordinates found; texture mapping may not work.")
    if not stats["mtllib"]:
        print("WARN: no mtllib declared; textured OBJ import may not work.")

    for mtl in stats["mtllib"]:
        candidates = [path.parent / mtl, materials_dir / mtl]
        if not any(c.exists() for c in candidates):
            print(f"WARN: missing referenced MTL: {mtl}")
        else:
            print(f"OK: MTL found: {mtl}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default="datasets/BOP_DATASETS/new_objects_raw")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    object_dir = raw_root / "object_models"
    materials_dir = raw_root / "materials"
    print(f"raw_root: {raw_root}")
    print(f"object_models: {object_dir}")
    print(f"materials: {materials_dir}")

    print("\nMaterial/texture files:")
    for p in sorted(materials_dir.glob("*")):
        if p.is_file():
            print(f"  {p.name}")

    obj_paths = sorted(object_dir.glob("*.obj"))
    if not obj_paths:
        raise FileNotFoundError(f"No .obj files found in {object_dir}")
    for obj_path in obj_paths:
        analyze_obj(obj_path, materials_dir)


if __name__ == "__main__":
    main()
