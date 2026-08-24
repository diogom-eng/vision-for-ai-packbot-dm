#!/usr/bin/env python3
import blenderproc as bproc

"""Render YCB-Video objects together with the custom orange as BOP train_pbr data."""

import argparse
import math
import os
import random

import bpy
import numpy as np


YCBV_K = np.array(
    [
        [1066.778, 0.0, 312.9869],
        [0.0, 1067.487, 241.3109],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


def look_at(origin: np.ndarray, camera_location: np.ndarray) -> np.ndarray:
    rotation = bproc.camera.rotation_from_forward_vec(
        origin - camera_location,
        inplane_rot=random.uniform(-0.08, 0.08),
    )
    return bproc.math.build_transformation_mat(camera_location, rotation)


def grid_positions(num_objects: int, spacing: float) -> list[np.ndarray]:
    cols = 6
    rows = int(math.ceil(num_objects / cols))
    positions = []
    for idx in range(num_objects):
        col = idx % cols
        row = idx // cols
        x = (col - (cols - 1) / 2.0) * spacing
        y = (row - (rows - 1) / 2.0) * spacing
        positions.append(np.array([x, y, 0.0], dtype=np.float32))
    return positions


def make_texture(style: str, size: int = 512) -> bpy.types.Image:
    yy, xx = np.indices((size, size))
    rng = np.random.default_rng(abs(hash(style)) % (2**32))

    if style == "bricks":
        brick_w, brick_h, mortar = 96, 42, 5
        row = yy // brick_h
        x_shifted = (xx + (row % 2) * (brick_w // 2)) % brick_w
        mortar_mask = (x_shifted < mortar) | ((yy % brick_h) < mortar)
        brick_noise = rng.normal(0.0, 0.035, (size, size, 1))
        rgb = np.array([0.52, 0.20, 0.14]) + brick_noise
        rgb[mortar_mask] = [0.70, 0.64, 0.57]
    elif style == "grass":
        noise = rng.normal(0.0, 0.12, (size, size, 1))
        stripes = 0.05 * np.sin(xx / 7.0)[..., None]
        rgb = np.array([0.20, 0.44, 0.17]) + noise + stripes
    elif style == "tiles":
        tile, grout = 76, 4
        grout_mask = ((xx % tile) < grout) | ((yy % tile) < grout)
        checker = ((xx // tile + yy // tile) % 2)[..., None] * 0.12
        rgb = np.array([0.58, 0.62, 0.61]) + checker
        rgb[grout_mask] = [0.28, 0.30, 0.30]
    else:
        noise = rng.normal(0.0, 0.05, (size, size, 1))
        rgb = np.array([0.45, 0.45, 0.42]) + noise

    rgba = np.concatenate([np.clip(rgb, 0.0, 1.0), np.ones((size, size, 1))], axis=2)
    image = bpy.data.images.new(f"{style}_texture", width=size, height=size, alpha=True)
    image.pixels = rgba.astype(np.float32).ravel()
    image.pack()
    return image


def create_texture_material(name: str, style: str):
    mat = bproc.material.create(name)
    image_node = mat.new_node("ShaderNodeTexImage")
    image_node.image = make_texture(style)
    bsdf = mat.get_the_one_node_with_type("BsdfPrincipled")
    mat.links.new(image_node.outputs["Color"], bsdf.inputs["Base Color"])
    mat.set_principled_shader_value("Roughness", 0.85)
    return mat



def place_on_floor(obj, location: np.ndarray, frame: int, floor_z: float = 0.0, clearance: float = 0.002) -> None:
    obj.set_location(location.tolist(), frame=frame)
    min_z = float(np.min(obj.get_bound_box(), axis=0)[2])
    if min_z < floor_z + clearance:
        location = location.copy()
        location[2] += floor_z + clearance - min_z
        obj.set_location(location.tolist(), frame=frame)

def keyframe_visibility(obj, visible: bool, frame: int) -> None:
    obj.blender_obj.hide_render = not visible
    obj.blender_obj.hide_viewport = not visible
    obj.blender_obj.keyframe_insert(data_path="hide_render", frame=frame)
    obj.blender_obj.keyframe_insert(data_path="hide_viewport", frame=frame)


def add_room_surfaces() -> list[tuple[str, list]]:
    surfaces = []
    for style in ["bricks", "grass", "tiles"]:
        floor = bproc.object.create_primitive("PLANE", size=2.2, location=[0.0, 0.0, 0.0])
        floor.set_name(f"{style}_floor")
        floor.replace_materials(create_texture_material(f"{style}_floor_mat", style))

        back_wall = bproc.object.create_primitive(
            "PLANE",
            size=2.2,
            location=[0.0, 0.8, 0.55],
            rotation=[math.radians(90), 0.0, 0.0],
        )
        back_wall.set_name(f"{style}_back_wall")
        back_wall.replace_materials(create_texture_material(f"{style}_wall_mat", style))
        surfaces.append((style, [floor, back_wall]))
    return surfaces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bop-root", default="datasets/BOP_DATASETS")
    parser.add_argument("--ycbv-root", default="datasets/BOP_DATASETS/ycbv")
    parser.add_argument("--orange-model-path", default="datasets/BOP_DATASETS/ycb_custom/models/obj_000017.obj")
    parser.add_argument("--output-dir", default=None, help="BOP root. Defaults to --bop-root. BlenderProc appends <dataset>/train_pbr.")
    parser.add_argument("--dataset-name", default="ycbv_orange")
    parser.add_argument("--orange-obj-id", type=int, default=22)
    parser.add_argument("--num-images", type=int, default=20)
    parser.add_argument("--scene-size", type=int, default=1000)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--spacing", type=float, default=0.16)
    parser.add_argument("--camera-distance-min", type=float, default=1.20)
    parser.add_argument("--camera-distance-max", type=float, default=1.65)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    bproc.init()
    bproc.camera.set_resolution(args.width, args.height)
    bproc.camera.set_intrinsics_from_K_matrix(YCBV_K, args.width, args.height)

    ycbv_objs = bproc.loader.load_bop_objs(
        bop_dataset_path=args.ycbv_root,
        obj_ids=list(range(1, 22)),
        object_model_unit="mm",
    )
    orange_objs = bproc.loader.load_obj(args.orange_model_path)
    if not orange_objs:
        raise RuntimeError(f"No orange object loaded from {args.orange_model_path}")

    orange = orange_objs[0]
    orange.set_name("022_orange")
    orange.set_cp("category_id", args.orange_obj_id)
    orange.set_cp("model_path", os.path.abspath(args.orange_model_path))

    target_objects = ycbv_objs + [orange]
    for obj in target_objects:
        obj.move_origin_to_bottom_mean_point()
        obj.set_cp("bop_dataset_name", args.dataset_name)

    room_surfaces = add_room_surfaces()

    light = bproc.types.Light()
    light.set_type("POINT")
    light.set_radius(1.2)

    positions = grid_positions(len(target_objects), args.spacing)
    scene_center = np.array([0.0, 0.03, 0.08], dtype=np.float32)

    for frame in range(args.num_images):
        active_style_index = frame % len(room_surfaces)
        for style_index, (_, surfaces) in enumerate(room_surfaces):
            for surface in surfaces:
                keyframe_visibility(surface, style_index == active_style_index, frame)

        random.shuffle(positions)
        for obj, base_pos in zip(target_objects, positions):
            jitter = np.random.uniform([-0.035, -0.035, 0.002], [0.035, 0.035, 0.002])
            location = base_pos + jitter
            obj.set_location(location.tolist(), frame=frame)
            obj.set_rotation_euler(
                [
                    random.uniform(-0.16, 0.16),
                    random.uniform(-0.16, 0.16),
                    random.uniform(0.0, 2.0 * math.pi),
                ],
                frame=frame,
            )
            place_on_floor(obj, location, frame=frame)

        azimuth = random.uniform(-0.35 * math.pi, 1.35 * math.pi)
        elevation = random.uniform(math.radians(45.0), math.radians(62.0))
        distance = random.uniform(args.camera_distance_min, args.camera_distance_max)
        camera_location = np.array(
            [
                distance * math.cos(elevation) * math.cos(azimuth),
                distance * math.cos(elevation) * math.sin(azimuth) - 0.15,
                distance * math.sin(elevation),
            ],
            dtype=np.float32,
        )
        bproc.camera.add_camera_pose(look_at(scene_center, camera_location), frame=frame)

        light.set_location(np.random.uniform([-0.7, -0.5, 1.2], [0.7, 0.5, 2.2]).tolist(), frame=frame)
        light.set_energy(random.uniform(350.0, 900.0), frame=frame)

    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    data = bproc.renderer.render()
    bproc.writer.write_bop(
        args.output_dir or args.bop_root,
        target_objects=target_objects,
        depths=data["depth"],
        colors=data["colors"],
        color_file_format="JPEG",
        jpg_quality=95,
        dataset=args.dataset_name,
        append_to_existing_output=True,
        depth_scale=1.0,
        annotation_unit="mm",
        frames_per_chunk=args.scene_size,
        calc_mask_info_coco=True,
    )


if __name__ == "__main__":
    main()
