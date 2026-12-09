#!/usr/bin/env python3
import blenderproc as bproc

"""Render a small BOP pose-check dataset for fruit/new objects 27-33."""

import argparse
import math
import random
import bpy
import numpy as np

YCBV_K = np.array(
    [[1066.778, 0.0, 312.9869], [0.0, 1067.487, 241.3109], [0.0, 0.0, 1.0]],
    dtype=np.float32,
)

FRUIT_OBJECTS = {
    27: "027_apple",
    28: "028_lemon",
    29: "029_strawberry",
    30: "030_pear",
    31: "031_peach",
    32: "032_plum",
    33: "033_golf_ball",
}


def look_at(origin, camera_location):
    rotation = bproc.camera.rotation_from_forward_vec(
        origin - camera_location,
        inplane_rot=random.uniform(-0.06, 0.06),
    )
    return bproc.math.build_transformation_mat(camera_location, rotation)


def make_texture(style, size=512):
    yy, xx = np.indices((size, size))
    rng = np.random.default_rng(abs(hash(style)) % (2**32))
    if style == "lab_table":
        noise = rng.normal(0.0, 0.035, (size, size, 1))
        rgb = np.array([0.52, 0.55, 0.52]) + noise
        stripe = (np.abs(xx - int(size * 0.25)) < 5) | (np.abs(yy - int(size * 0.72)) < 5)
        rgb[stripe] = [0.04, 0.36, 0.31]
    elif style == "tiles":
        tile, grout = 76, 4
        grout_mask = ((xx % tile) < grout) | ((yy % tile) < grout)
        checker = ((xx // tile + yy // tile) % 2)[..., None] * 0.12
        rgb = np.array([0.58, 0.62, 0.61]) + checker
        rgb[grout_mask] = [0.28, 0.30, 0.30]
    elif style == "wood":
        grain = 0.12 * np.sin(xx / 13.0 + 0.8 * np.sin(yy / 31.0))[..., None]
        noise = rng.normal(0.0, 0.035, (size, size, 1))
        rgb = np.array([0.50, 0.32, 0.18]) + grain + noise
    else:
        noise = rng.normal(0.0, 0.055, (size, size, 1))
        rgb = np.array([0.46, 0.47, 0.45]) + noise
    rgba = np.concatenate([np.clip(rgb, 0.0, 1.0), np.ones((size, size, 1))], axis=2)
    image = bpy.data.images.new(f"{style}_texture", width=size, height=size, alpha=True)
    image.pixels = rgba.astype(np.float32).ravel()
    image.pack()
    return image


def create_texture_material(name, style):
    mat = bproc.material.create(name)
    image_node = mat.new_node("ShaderNodeTexImage")
    image_node.image = make_texture(style)
    bsdf = mat.get_the_one_node_with_type("BsdfPrincipled")
    mat.links.new(image_node.outputs["Color"], bsdf.inputs["Base Color"])
    mat.set_principled_shader_value("Roughness", 0.82)
    return mat


def add_surfaces():
    surfaces = []
    for style in ("lab_table", "tiles", "wood", "concrete"):
        floor = bproc.object.create_primitive("PLANE", size=1.6, location=[0.0, 0.0, 0.0])
        floor.set_name(f"{style}_floor")
        floor.replace_materials(create_texture_material(f"{style}_floor_mat", style))
        wall = bproc.object.create_primitive(
            "PLANE",
            size=1.6,
            location=[0.0, 0.65, 0.45],
            rotation=[math.radians(90), 0.0, 0.0],
        )
        wall.set_name(f"{style}_wall")
        wall.replace_materials(create_texture_material(f"{style}_wall_mat", "concrete" if style != "tiles" else "tiles"))
        surfaces.append([floor, wall])
    return surfaces


def keyframe_visibility(obj, visible, frame):
    obj.blender_obj.hide_render = not visible
    obj.blender_obj.hide_viewport = not visible
    obj.blender_obj.keyframe_insert(data_path="hide_render", frame=frame)
    obj.blender_obj.keyframe_insert(data_path="hide_viewport", frame=frame)


def place_on_floor(obj, location, frame, clearance=0.002):
    obj.set_location(location.tolist(), frame=frame)
    min_z = float(np.min(obj.get_bound_box(), axis=0)[2])
    if min_z < clearance:
        location = location.copy()
        location[2] += clearance - min_z
        obj.set_location(location.tolist(), frame=frame)


def load_fruit_objects(models_dir, dataset_name):
    objects = []
    for obj_id, name in FRUIT_OBJECTS.items():
        path = f"{models_dir}/obj_{obj_id:06d}.obj"
        loaded = bproc.loader.load_obj(path)
        if not loaded:
            raise RuntimeError(f"Could not load {path}")
        obj = loaded[0]
        obj.set_name(name)
        obj.set_cp("category_id", obj_id)
        obj.set_cp("bop_dataset_name", dataset_name)
        objects.append(obj)
    return objects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bop-root", default="datasets/BOP_DATASETS")
    parser.add_argument("--models-dir", default="datasets/BOP_DATASETS/ycbv_fruit_objects_textured/models")
    parser.add_argument("--dataset-name", default="ycbv_fruit_posecheck_20")
    parser.add_argument("--num-images", type=int, default=20)
    parser.add_argument("--scene-size", type=int, default=1000)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=2700)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    bproc.init()
    bproc.camera.set_resolution(args.width, args.height)
    bproc.camera.set_intrinsics_from_K_matrix(YCBV_K, args.width, args.height)

    objects = load_fruit_objects(args.models_dir, args.dataset_name)
    surfaces = add_surfaces()

    light = bproc.types.Light()
    light.set_type("POINT")
    light.set_radius(1.1)

    base_positions = [
        np.array([-0.22, -0.08, 0.002], dtype=np.float32),
        np.array([0.18, -0.07, 0.002], dtype=np.float32),
        np.array([-0.16, 0.12, 0.002], dtype=np.float32),
        np.array([0.18, 0.14, 0.002], dtype=np.float32),
    ]
    scene_center = np.array([0.0, 0.02, 0.08], dtype=np.float32)

    for frame in range(args.num_images):
        active_style = frame % len(surfaces)
        for i, pair in enumerate(surfaces):
            for surf in pair:
                keyframe_visibility(surf, i == active_style, frame)

        random.shuffle(base_positions)
        for obj, base in zip(objects, base_positions):
            jitter = np.random.uniform([-0.035, -0.035, 0.0], [0.035, 0.035, 0.0])
            location = base + jitter
            obj.set_rotation_euler(
                [
                    random.uniform(-0.20, 0.20),
                    random.uniform(-0.20, 0.20),
                    random.uniform(0.0, 2.0 * math.pi),
                ],
                frame=frame,
            )
            place_on_floor(obj, location, frame)
            keyframe_visibility(obj, True, frame)

        azimuth = random.uniform(-0.15 * math.pi, 1.15 * math.pi)
        elevation = random.uniform(math.radians(38), math.radians(62))
        distance = random.uniform(0.85, 1.25)
        camera_location = np.array(
            [
                distance * math.cos(elevation) * math.cos(azimuth),
                distance * math.cos(elevation) * math.sin(azimuth) - 0.12,
                distance * math.sin(elevation),
            ],
            dtype=np.float32,
        )
        bproc.camera.add_camera_pose(look_at(scene_center, camera_location), frame=frame)
        light.set_location(np.random.uniform([-0.7, -0.55, 0.75], [0.7, 0.55, 1.8]).tolist(), frame=frame)
        light.set_energy(random.uniform(260.0, 900.0), frame=frame)

    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    data = bproc.renderer.render()
    bproc.writer.write_bop(
        args.bop_root,
        target_objects=objects,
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
