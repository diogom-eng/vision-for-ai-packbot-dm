#!/usr/bin/env python3
"""Generate GDRN farthest-point samples for extra object models 23-26."""

import argparse
import os.path as osp
import sys

import mmcv

ROOT = osp.normpath(osp.join(osp.dirname(osp.abspath(__file__)), "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.utils.data_utils import get_fps_and_center
from lib.pysixd import inout


def ensure_triangular_ascii_ply(path):
    lines = open(path, "r", encoding="ascii").read().splitlines()
    try:
        end_header = lines.index("end_header")
    except ValueError as exc:
        raise ValueError(f"Invalid PLY header: {path}") from exc

    vertex_count = None
    face_count = None
    for line in lines[: end_header + 1]:
        fields = line.split()
        if fields[:2] == ["element", "vertex"]:
            vertex_count = int(fields[2])
        elif fields[:2] == ["element", "face"]:
            face_count = int(fields[2])
    if vertex_count is None or face_count is None:
        raise ValueError(f"Missing vertex/face counts in {path}")

    vertex_lines = lines[end_header + 1 : end_header + 1 + vertex_count]
    raw_faces = lines[end_header + 1 + vertex_count : end_header + 1 + vertex_count + face_count]
    triangles = []
    changed = False
    for line in raw_faces:
        values = [int(value) for value in line.split()]
        count, indices = values[0], values[1:]
        if count != len(indices) or count < 3:
            raise ValueError(f"Invalid face in {path}: {line}")
        if count != 3:
            changed = True
        for index in range(1, count - 1):
            triangles.append((indices[0], indices[index], indices[index + 1]))

    if not changed:
        return

    header = lines[: end_header + 1]
    for index, line in enumerate(header):
        if line.startswith("element face "):
            header[index] = f"element face {len(triangles)}"
            break
    with open(path, "w", encoding="ascii") as handle:
        handle.write("\n".join(header) + "\n")
        handle.write("\n".join(vertex_lines) + "\n")
        for a, b, c in triangles:
            handle.write(f"3 {a} {b} {c}\n")
    print(f"triangulated {path}: {face_count} -> {len(triangles)} faces")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models-dir",
        default="datasets/BOP_DATASETS/ycbv_extra_objects_lod/models",
    )
    parser.add_argument("--obj-ids", default="23,24,25,26")
    args = parser.parse_args()

    obj_ids = [int(value) for value in args.obj_ids.split(",") if value.strip()]
    fps_dict = {}
    for obj_id in obj_ids:
        model_path = osp.join(args.models_dir, f"obj_{obj_id:06d}.ply")
        ensure_triangular_ascii_ply(model_path)
        model = inout.load_ply(model_path, vertex_scale=1.0)
        fps_dict[str(obj_id)] = {}
        for num_fps in (4, 8, 12, 16, 20, 32, 64, 128, 256):
            fps_dict[str(obj_id)][f"fps{num_fps}_and_center"] = get_fps_and_center(
                model["pts"], num_fps=num_fps, init_center=True
            )
        print(f"prepared FPS points for obj_id={obj_id}: {model_path}")

    output_path = osp.join(args.models_dir, "fps_points.pkl")
    mmcv.dump(fps_dict, output_path)
    print(f"wrote: {output_path}")


if __name__ == "__main__":
    main()
