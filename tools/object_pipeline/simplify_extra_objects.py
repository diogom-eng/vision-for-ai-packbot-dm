#!/usr/bin/env python3
import blenderproc as bproc

"""Create lower-detail copies of the extra objects for rendering and pose use."""

import argparse
import json
import shutil
from pathlib import Path

import bpy
import numpy as np


OBJECT_TARGETS = {
    23: None,
    24: None,
    25: 30000,
    26: 20000,
}


def mesh_stats(obj):
    mesh = obj.blender_obj.data
    vertices = np.asarray([vertex.co[:] for vertex in mesh.vertices], dtype=np.float64)
    return vertices, len(mesh.polygons)


def model_info(vertices):
    minimum = vertices.min(axis=0)
    maximum = vertices.max(axis=0)
    extent = maximum - minimum
    return {
        "diameter": float(np.linalg.norm(extent) * 1000.0),
        "min_x": float(minimum[0] * 1000.0),
        "min_y": float(minimum[1] * 1000.0),
        "min_z": float(minimum[2] * 1000.0),
        "size_x": float(extent[0] * 1000.0),
        "size_y": float(extent[1] * 1000.0),
        "size_z": float(extent[2] * 1000.0),
    }


def select_only(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.blender_obj.hide_set(False)
    obj.blender_obj.hide_viewport = False
    obj.blender_obj.select_set(True)
    bpy.context.view_layer.objects.active = obj.blender_obj


def decimate(obj, target_faces):
    _, original_faces = mesh_stats(obj)
    if target_faces is None or original_faces <= target_faces:
        return original_faces

    select_only(obj)
    modifier = obj.blender_obj.modifiers.new(name="render_lod_decimate", type="DECIMATE")
    modifier.decimate_type = "COLLAPSE"
    modifier.ratio = max(0.01, min(1.0, target_faces / float(original_faces)))
    modifier.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    return original_faces


def export_obj(obj, output_path):
    select_only(obj)
    bpy.ops.wm.obj_export(
        filepath=str(output_path),
        export_selected_objects=True,
        export_materials=True,
        export_uv=True,
        export_normals=True,
        export_triangulated_mesh=True,
        path_mode="AUTO",
    )


def normalize_mtl_texture(output_path, texture_name):
    mtl_path = output_path.with_suffix(".mtl")
    lines = []
    for line in mtl_path.read_text().splitlines():
        if line.startswith("map_Kd "):
            line = f"map_Kd {texture_name}"
        lines.append(line)
    mtl_path.write_text("\n".join(lines) + "\n")


def write_ascii_ply(obj, output_path):
    mesh = obj.blender_obj.data
    vertices = np.asarray([vertex.co[:] for vertex in mesh.vertices], dtype=np.float64)
    faces = [tuple(poly.vertices) for poly in mesh.polygons]

    with output_path.open("w") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(vertices)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write(f"element face {len(faces)}\n")
        handle.write("property list uchar int vertex_indices\n")
        handle.write("end_header\n")
        for vertex in vertices:
            handle.write(f"{vertex[0]:.9f} {vertex[1]:.9f} {vertex[2]:.9f}\n")
        for face in faces:
            handle.write(f"{len(face)} {' '.join(str(index) for index in face)}\n")


def copy_light_object(obj_id, source_textured, source_bop, output_textured, output_bop):
    stem = f"obj_{obj_id:06d}"
    for suffix in (".obj", ".mtl", ".jpg", ".png"):
        source = source_textured / f"{stem}{suffix}"
        if source.exists():
            shutil.copy2(source, output_textured / source.name)
    shutil.copy2(source_bop / f"{stem}.ply", output_bop / f"{stem}.ply")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-textured",
        default="datasets/BOP_DATASETS/ycbv_extra_objects_textured/models",
    )
    parser.add_argument(
        "--source-bop",
        default="datasets/BOP_DATASETS/ycbv_extra_objects/models",
    )
    parser.add_argument(
        "--output-textured",
        default="datasets/BOP_DATASETS/ycbv_extra_objects_textured_lod/models",
    )
    parser.add_argument(
        "--output-bop",
        default="datasets/BOP_DATASETS/ycbv_extra_objects_lod/models",
    )
    args = parser.parse_args()

    source_textured = Path(args.source_textured)
    source_bop = Path(args.source_bop)
    output_textured = Path(args.output_textured)
    output_bop = Path(args.output_bop)
    output_textured.mkdir(parents=True, exist_ok=True)
    output_bop.mkdir(parents=True, exist_ok=True)

    bproc.init()
    infos = {}

    source_infos = json.loads((source_bop / "models_info.json").read_text())
    for obj_id, target_faces in OBJECT_TARGETS.items():
        stem = f"obj_{obj_id:06d}"
        if target_faces is None:
            copy_light_object(
                obj_id,
                source_textured,
                source_bop,
                output_textured,
                output_bop,
            )
            infos[str(obj_id)] = source_infos[str(obj_id)]
            print(f"{obj_id}: copied unchanged")
            continue

        loaded = bproc.loader.load_obj(str(source_textured / f"{stem}.obj"))
        if not loaded:
            raise RuntimeError(f"Could not load {stem}.obj")
        obj = loaded[0]

        original_faces = decimate(obj, target_faces)
        vertices, final_faces = mesh_stats(obj)
        output_obj = output_textured / f"{stem}.obj"
        export_obj(obj, output_obj)
        write_ascii_ply(obj, output_bop / f"{stem}.ply")

        texture_name = None
        for extension in (".jpg", ".png"):
            texture = source_textured / f"{stem}{extension}"
            if texture.exists():
                shutil.copy2(texture, output_textured / texture.name)
                texture_name = texture.name
        if texture_name is None:
            raise FileNotFoundError(f"No texture found for {stem}")
        normalize_mtl_texture(output_obj, texture_name)

        infos[str(obj_id)] = model_info(vertices)
        print(
            f"{obj_id}: faces {original_faces} -> {final_faces}, "
            f"vertices={len(vertices)}"
        )

        bpy.data.objects.remove(obj.blender_obj, do_unlink=True)

    for output_dir in (output_textured, output_bop):
        (output_dir / "models_info.json").write_text(json.dumps(infos, indent=2) + "\n")

    print(f"Wrote textured LOD models to: {output_textured}")
    print(f"Wrote BOP LOD models to: {output_bop}")


if __name__ == "__main__":
    main()
