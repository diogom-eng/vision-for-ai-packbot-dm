#!/usr/bin/env python3
"""Prepare the custom YCB orange mesh for BOP-style rendering/training."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path


def parse_vertices(obj_path: Path) -> list[tuple[float, float, float]]:
    vertices: list[tuple[float, float, float]] = []
    with obj_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("v "):
                parts = line.split()
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if not vertices:
        raise ValueError(f"No vertices found in {obj_path}")
    return vertices


def bounds(vertices: list[tuple[float, float, float]]) -> dict[str, float]:
    xs, ys, zs = zip(*vertices)
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    size_x = max_x - min_x
    size_y = max_y - min_y
    size_z = max_z - min_z
    return {
        "min_x": min_x,
        "min_y": min_y,
        "min_z": min_z,
        "size_x": size_x,
        "size_y": size_y,
        "size_z": size_z,
        "diameter": math.sqrt(size_x**2 + size_y**2 + size_z**2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        default="datasets/BOP_DATASETS/ycb_custom/orange/017_orange 2/google_64k",
        help="Directory containing textured.obj, textured.mtl and texture_map.png.",
    )
    parser.add_argument(
        "--dataset-root",
        default="datasets/BOP_DATASETS/ycb_custom",
        help="Output BOP-style dataset root.",
    )
    parser.add_argument("--obj-id", type=int, default=17)
    parser.add_argument("--object-name", default="017_orange")
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    dataset_root = Path(args.dataset_root)
    models_dir = dataset_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    source_obj = source_dir / "textured.obj"
    source_mtl = source_dir / "textured.mtl"
    source_tex = source_dir / "texture_map.png"
    if not source_tex.exists():
        source_tex = source_dir / "textured.png"
    for path in [source_obj, source_mtl, source_tex]:
        if not path.exists():
            raise FileNotFoundError(path)

    dst_obj = models_dir / f"obj_{args.obj_id:06d}.obj"
    dst_mtl = models_dir / f"obj_{args.obj_id:06d}.mtl"
    dst_tex = models_dir / f"obj_{args.obj_id:06d}.png"

    obj_text = source_obj.read_text(encoding="utf-8")
    obj_text = obj_text.replace("mtllib textured.mtl", f"mtllib {dst_mtl.name}")
    dst_obj.write_text(obj_text, encoding="utf-8")

    mtl_text = source_mtl.read_text(encoding="utf-8")
    mtl_text = mtl_text.replace("map_Kd texture_map.png", f"map_Kd {dst_tex.name}")
    mtl_text = mtl_text.replace("map_Kd textured.png", f"map_Kd {dst_tex.name}")
    dst_mtl.write_text(mtl_text, encoding="utf-8")
    shutil.copy2(source_tex, dst_tex)

    info_m = bounds(parse_vertices(source_obj))
    info_mm = {key: value * 1000.0 for key, value in info_m.items()}
    models_info = {
        str(args.obj_id): {
            "diameter": info_mm["diameter"],
            "min_x": info_mm["min_x"],
            "min_y": info_mm["min_y"],
            "min_z": info_mm["min_z"],
            "size_x": info_mm["size_x"],
            "size_y": info_mm["size_y"],
            "size_z": info_mm["size_z"],
        }
    }
    (models_dir / "models_info.json").write_text(json.dumps(models_info, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {dst_obj}")
    print(f"Wrote {models_dir / 'models_info.json'}")
    print(f"Object diameter: {info_mm['diameter']:.3f} mm")


if __name__ == "__main__":
    main()
