#!/usr/bin/env python3
"""Prepare the orange model folder required by GDRN.

The detector/rendering setup keeps the orange as obj_000017 under ycb_custom,
while the YCBV+orange detector uses obj_id=22 to avoid colliding with YCBV
scissors. GDRN expects a BOP-style model_dir containing obj_000022.ply,
models_info.json, and fps_points.pkl.
"""

import json
import os
import os.path as osp
import sys

import mmcv

ROOT = osp.normpath(osp.join(osp.dirname(osp.abspath(__file__)), "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.utils.data_utils import get_fps_and_center
from lib.pysixd import inout


SRC_OBJ = osp.join(ROOT, "datasets/BOP_DATASETS/ycb_custom/models/obj_000017.obj")
SRC_INFO = osp.join(ROOT, "datasets/BOP_DATASETS/ycb_custom/models/models_info.json")
OUT_DIR = osp.join(ROOT, "datasets/BOP_DATASETS/ycbv_orange/models")
OUT_PLY = osp.join(OUT_DIR, "obj_000022.ply")
OUT_INFO = osp.join(OUT_DIR, "models_info.json")
OUT_FPS = osp.join(OUT_DIR, "fps_points.pkl")


def parse_obj(path):
    vertices = []
    faces = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                _, x, y, z, *_ = line.split()
                vertices.append((float(x), float(y), float(z)))
            elif line.startswith("f "):
                idxs = []
                for item in line.split()[1:]:
                    idx = item.split("/")[0]
                    if idx:
                        idxs.append(int(idx) - 1)
                if len(idxs) >= 3:
                    # Triangulate polygons defensively.
                    for i in range(1, len(idxs) - 1):
                        faces.append((idxs[0], idxs[i], idxs[i + 1]))
    if not vertices or not faces:
        raise RuntimeError(f"OBJ parse failed for {path}: {len(vertices)} vertices, {len(faces)} faces")
    return vertices, faces


def write_ascii_ply(path, vertices, faces):
    with open(path, "w", encoding="ascii") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for x, y, z in vertices:
            f.write(f"{x:.9f} {y:.9f} {z:.9f}\n")
        for a, b, c in faces:
            f.write(f"3 {a} {b} {c}\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    vertices, faces = parse_obj(SRC_OBJ)
    write_ascii_ply(OUT_PLY, vertices, faces)

    with open(SRC_INFO, "r", encoding="utf-8") as f:
        src_info = json.load(f)
    orange_info = src_info["17"]
    with open(OUT_INFO, "w", encoding="utf-8") as f:
        json.dump({"22": orange_info}, f, indent=2, sort_keys=True)

    model = inout.load_ply(OUT_PLY, vertex_scale=1.0)
    fps_dict = {"22": {}}
    for num_fps in (4, 8, 12, 16, 20, 32, 64, 128, 256):
        fps_dict["22"][f"fps{num_fps}_and_center"] = get_fps_and_center(
            model["pts"], num_fps=num_fps, init_center=True
        )
    mmcv.dump(fps_dict, OUT_FPS)

    print(f"Wrote {OUT_PLY}")
    print(f"Wrote {OUT_INFO}")
    print(f"Wrote {OUT_FPS}")


if __name__ == "__main__":
    main()
