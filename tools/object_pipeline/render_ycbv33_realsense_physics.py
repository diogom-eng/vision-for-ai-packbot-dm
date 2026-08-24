#!/usr/bin/env python3
import blenderproc as bproc

"""Render YCBV21 plus custom objects 22-33 with gravity and RealSense intrinsics."""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import bpy
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from render_ycbv_orange_extra_fruit_bop_pose_safe import (
    EXTRA_COLOR_VARIANTS,
    EXTRA_OBJECTS,
    FRUIT_COLOR_VARIANTS,
    FRUIT_OBJECTS,
    build_variant_cache,
    create_orange_material,
    create_texture_material,
    force_editable_for_bop_writer,
    force_opaque_materials,
    randomize_object_appearance,
    triangulate_mesh_for_bop_writer,
)


GENERAL_STYLES = (
    ("tiles", "blue_white_wall"),
    ("wood", "paper"),
    ("concrete", "concrete"),
    ("paper", "tiles"),
    ("dark_mat", "concrete"),
    ("lab_table", "blue_white_wall"),
)


def create_solid_material(name: str, rgba: list[float], roughness: float = 0.75):
    material = bproc.material.create(name)
    material.set_principled_shader_value("Base Color", rgba)
    material.set_principled_shader_value("Roughness", roughness)
    return material


def load_camera_profile(path: str) -> tuple[np.ndarray, int, int]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    profile = document["render_color"]
    K = np.asarray(profile["K"], dtype=np.float32).reshape(3, 3)
    return K, int(profile["width"]), int(profile["height"])


def look_at(target: np.ndarray, camera_location: np.ndarray, inplane_limit: float) -> np.ndarray:
    rotation = bproc.camera.rotation_from_forward_vec(
        target - camera_location,
        inplane_rot=random.uniform(-inplane_limit, inplane_limit),
    )
    return bproc.math.build_transformation_mat(camera_location, rotation)


def create_room(scene_mode: str, seed: int):
    if scene_mode == "lab":
        floor_style, wall_style = "lab_table", "blue_white_wall"
    else:
        floor_style, wall_style = GENERAL_STYLES[seed % len(GENERAL_STYLES)]

    table = bproc.object.create_primitive(
        "CUBE",
        scale=[0.68, 0.43, 0.04],
        location=[0.0, 0.0, -0.04],
    )
    table.set_name("physics_table")
    table.replace_materials(create_texture_material(f"{scene_mode}_table_mat", floor_style))
    table.enable_rigidbody(active=False, collision_shape="BOX", friction=0.85)

    if scene_mode == "lab":
        wall = bproc.object.create_primitive(
            "CUBE", scale=[1.35, 0.025, 0.34], location=[0.0, 0.72, 0.34]
        )
        wall.set_name("lab_blue_wall")
        wall.replace_materials(create_solid_material("lab_blue_wall_mat", [0.015, 0.12, 0.34, 1.0]))
        upper_wall = bproc.object.create_primitive(
            "CUBE", scale=[1.35, 0.025, 0.45], location=[0.0, 0.72, 1.13]
        )
        upper_wall.set_name("lab_white_wall")
        upper_wall.replace_materials(create_solid_material("lab_white_wall_mat", [0.62, 0.64, 0.61, 1.0]))

        pedestal = bproc.object.create_primitive(
            "CUBE", scale=[0.18, 0.12, 0.42], location=[0.0, 0.78, 0.45]
        )
        pedestal.set_name("lab_robot_pedestal")
        pedestal.replace_materials(create_solid_material("lab_robot_dark", [0.025, 0.03, 0.035, 1.0], 0.55))
        for side in (-1.0, 1.0):
            arm = bproc.object.create_primitive(
                "CYLINDER",
                radius=0.09,
                depth=0.72,
                location=[side * 0.79, 0.53, 0.42],
                rotation=[0.0, math.radians(8.0 * side), 0.0],
            )
            arm.set_name(f"lab_robot_arm_{int(side)}")
            arm.replace_materials(create_solid_material(f"lab_robot_red_{int(side)}", [0.32, 0.025, 0.018, 1.0], 0.5))
    else:
        wall = bproc.object.create_primitive(
            "PLANE",
            size=2.6,
            location=[0.0, 0.72, 0.72],
            rotation=[math.radians(90.0), 0.0, 0.0],
        )
        wall.set_name("scene_back_wall")
        wall.replace_materials(create_texture_material(f"{scene_mode}_wall_mat", wall_style))

    # Invisible rails keep long simulations on the table without changing RGB.
    rails = []
    rail_defs = (
        ([0.0, 0.445, 0.16], [0.72, 0.015, 0.16]),
        ([0.0, -0.445, 0.16], [0.72, 0.015, 0.16]),
        ([0.695, 0.0, 0.16], [0.015, 0.43, 0.16]),
        ([-0.695, 0.0, 0.16], [0.015, 0.43, 0.16]),
    )
    for index, (location, scale) in enumerate(rail_defs):
        rail = bproc.object.create_primitive("CUBE", scale=scale, location=location)
        rail.set_name(f"physics_guard_{index}")
        rail.enable_rigidbody(active=False, collision_shape="BOX", friction=0.7)
        rail.blender_obj.hide_render = True
        rails.append(rail)
    return table, wall, rails


def load_target_objects(args):
    if not 1 <= args.ycbv_objects_per_chunk <= 21:
        raise ValueError("--ycbv-objects-per-chunk must be between 1 and 21")
    ycbv_ids = sorted(random.sample(range(1, 22), args.ycbv_objects_per_chunk))
    print(f"YCBV objects selected for this chunk: {ycbv_ids}")
    ycbv_objs = bproc.loader.load_bop_objs(
        bop_dataset_path=args.ycbv_root,
        obj_ids=ycbv_ids,
        object_model_unit="mm",
    )

    orange_objs = bproc.loader.load_obj(args.orange_model_path)
    if not orange_objs:
        raise RuntimeError(f"No orange object loaded from {args.orange_model_path}")
    orange = orange_objs[0]
    orange.set_name("022_orange")
    orange.set_cp("category_id", 22)
    if args.force_procedural_orange:
        orange.replace_materials(create_orange_material())

    extra_objs = []
    for obj_id, obj_name in EXTRA_OBJECTS.items():
        model_path = os.path.join(args.extra_models_dir, f"obj_{obj_id:06d}.obj")
        loaded = bproc.loader.load_obj(model_path)
        if not loaded:
            raise RuntimeError(f"No object loaded from {model_path}")
        obj = loaded[0]
        obj.set_name(obj_name)
        obj.set_cp("category_id", obj_id)
        extra_objs.append(obj)

    fruit_objs = []
    for obj_id, obj_name in FRUIT_OBJECTS.items():
        model_path = os.path.join(args.fruit_models_dir, f"obj_{obj_id:06d}.obj")
        loaded = bproc.loader.load_obj(model_path)
        if not loaded:
            raise RuntimeError(f"No object loaded from {model_path}")
        obj = loaded[0]
        obj.set_name(obj_name)
        obj.set_cp("category_id", obj_id)
        force_opaque_materials(obj)
        fruit_objs.append(obj)

    targets = ycbv_objs + [orange] + extra_objs + fruit_objs
    for obj in targets:
        obj.set_cp("bop_dataset_name", args.dataset_name)
        triangulate_mesh_for_bop_writer(obj)
        obj.enable_rigidbody(
            active=True,
            collision_shape="CONVEX_HULL",
            collision_margin=0.001,
            mass_factor=650.0,
            friction=0.62,
            angular_damping=0.55,
            linear_damping=0.25,
        )
    return targets, extra_objs, fruit_objs


def spawn_layout(objects) -> None:
    columns = 7
    rows = int(math.ceil(len(objects) / columns))
    cells = []
    for index in range(len(objects)):
        col = index % columns
        row = index // columns
        x = np.interp(col, [0, columns - 1], [-0.56, 0.56])
        y = np.interp(row, [0, max(rows - 1, 1)], [-0.32, 0.32])
        cells.append(np.array([x, y], dtype=np.float32))
    random.shuffle(cells)
    random.shuffle(objects)

    bpy.context.scene.frame_set(0)
    for obj, cell in zip(objects, cells):
        jitter = np.random.uniform([-0.035, -0.025], [0.035, 0.025])
        obj.set_location([float(cell[0] + jitter[0]), float(cell[1] + jitter[1]), random.uniform(0.18, 0.48)])
        obj.set_rotation_euler(
            [
                random.uniform(0.0, 2.0 * math.pi),
                random.uniform(0.0, 2.0 * math.pi),
                random.uniform(0.0, 2.0 * math.pi),
            ]
        )


def sample_camera(scene_mode: str, target: np.ndarray) -> np.ndarray:
    if scene_mode == "lab":
        azimuth = random.uniform(math.radians(-112.0), math.radians(-68.0))
        elevation = random.uniform(math.radians(48.0), math.radians(68.0))
        distance = random.uniform(1.05, 1.42)
        inplane_limit = math.radians(2.0)
    else:
        azimuth = random.uniform(-math.pi, math.pi)
        elevation = random.uniform(math.radians(30.0), math.radians(74.0))
        distance = random.uniform(0.95, 1.75)
        inplane_limit = math.radians(7.0)
    location = np.array(
        [
            distance * math.cos(elevation) * math.cos(azimuth),
            distance * math.cos(elevation) * math.sin(azimuth),
            distance * math.sin(elevation),
        ],
        dtype=np.float32,
    )
    return look_at(target, location, inplane_limit)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bop-root", default="datasets/BOP_DATASETS")
    parser.add_argument("--ycbv-root", default="datasets/BOP_DATASETS/ycbv")
    parser.add_argument("--orange-model-path", default="datasets/BOP_DATASETS/ycb_custom_centered/models/obj_000017.obj")
    parser.add_argument("--extra-models-dir", default="datasets/BOP_DATASETS/ycbv_extra_objects_textured/models")
    parser.add_argument("--fruit-models-dir", default="datasets/BOP_DATASETS/ycbv_fruit_objects_textured/models")
    parser.add_argument("--camera-profile", default="configs/camera/camera_profile_realsense_lab.json")
    parser.add_argument("--dataset-name", default="ycbv33_realsense_physics_50000")
    parser.add_argument("--scene-mode", choices=("general", "lab"), default="general")
    parser.add_argument("--num-images", type=int, default=20)
    parser.add_argument("--views-per-layout", type=int, default=5)
    parser.add_argument("--ycbv-objects-per-chunk", type=int, default=10)
    parser.add_argument("--scene-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=22000)
    parser.add_argument("--gpu-only", action="store_true")
    parser.add_argument("--render-samples", type=int, default=32)
    parser.add_argument("--physics-min-time", type=float, default=1.5)
    parser.add_argument("--physics-max-time", type=float, default=5.0)
    parser.add_argument("--force-procedural-orange", action="store_true")
    args = parser.parse_args()

    if args.num_images % args.views_per_layout != 0:
        raise ValueError("--num-images must be divisible by --views-per-layout")

    random.seed(args.seed)
    np.random.seed(args.seed)
    bproc.init()
    if args.gpu_only:
        bproc.renderer.set_render_devices(desired_gpu_device_type="OPTIX", desired_gpu_ids=[0])
    bproc.renderer.set_max_amount_of_samples(args.render_samples)

    K, width, height = load_camera_profile(args.camera_profile)
    bproc.camera.set_resolution(width, height)
    bproc.camera.set_intrinsics_from_K_matrix(K, width, height)

    targets, extra_objs, fruit_objs = load_target_objects(args)
    extra_cache = build_variant_cache(extra_objs, EXTRA_COLOR_VARIANTS)
    fruit_cache = build_variant_cache(fruit_objs, FRUIT_COLOR_VARIANTS)
    for obj in extra_objs:
        randomize_object_appearance(obj, extra_cache)
    for obj in fruit_objs:
        randomize_object_appearance(obj, fruit_cache)

    create_room(args.scene_mode, args.seed)

    light = bproc.types.Light()
    light.set_type("AREA")
    light.set_radius(0.9)

    poses_by_object = {obj: [] for obj in targets}
    layout_count = args.num_images // args.views_per_layout
    for layout_index in range(layout_count):
        print(f"Physics layout {layout_index + 1}/{layout_count}")
        spawn_layout(list(targets))
        bproc.object.simulate_physics_and_fix_final_poses(
            min_simulation_time=args.physics_min_time,
            max_simulation_time=args.physics_max_time,
            check_object_interval=1.0,
            object_stopped_location_threshold=0.008,
            object_stopped_rotation_threshold=0.08,
            substeps_per_frame=8,
            solver_iters=12,
        )
        for obj in targets:
            poses_by_object[obj].append(
                (
                    np.asarray(obj.get_location(), dtype=np.float32).copy(),
                    np.asarray(obj.get_rotation_euler(), dtype=np.float32).copy(),
                )
            )

    for layout_index in range(layout_count):
        for view_index in range(args.views_per_layout):
            frame = layout_index * args.views_per_layout + view_index
            for obj in targets:
                location, rotation = poses_by_object[obj][layout_index]
                obj.set_location(location.tolist(), frame=frame)
                obj.set_rotation_euler(rotation.tolist(), frame=frame)

            target = np.array(
                [random.uniform(-0.14, 0.14), random.uniform(-0.10, 0.10), random.uniform(0.04, 0.14)],
                dtype=np.float32,
            )
            bproc.camera.add_camera_pose(sample_camera(args.scene_mode, target), frame=frame)
            if args.scene_mode == "lab":
                light.set_location(
                    [random.uniform(-0.35, 0.35), random.uniform(-0.25, 0.25), random.uniform(1.25, 1.85)],
                    frame=frame,
                )
                light.set_energy(random.uniform(140.0, 320.0), frame=frame)
            else:
                light.set_location(
                    np.random.uniform([-0.9, -0.8, 0.8], [0.9, 0.8, 2.2]).tolist(),
                    frame=frame,
                )
                light.set_energy(random.uniform(260.0, 1050.0), frame=frame)

    bpy.context.scene.rigidbody_world.enabled = False
    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    data = bproc.renderer.render()
    force_editable_for_bop_writer(targets)
    bproc.writer.write_bop(
        args.bop_root,
        target_objects=targets,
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
