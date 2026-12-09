#!/usr/bin/env python3
import blenderproc as bproc

"""Render the 33-object physical dataset in author-like and lab domains."""

import argparse
import colorsys
import json
import math
import os
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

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
    ("bricks", "bricks"),
    ("grass", "grass"),
    ("tiles", "tiles"),
    ("lab_table", "blue_white_wall"),
    ("wood", "paper"),
    ("concrete", "blue_white_wall"),
    ("dark_mat", "concrete"),
    ("paper", "tiles"),
)

YCBV_K = np.array(
    [[1066.778, 0.0, 312.9869], [0.0, 1067.487, 241.3109], [0.0, 0.0, 1.0]],
    dtype=np.float32,
)
YCBV_CMU_K = np.array(
    [[1077.836, 0.0, 323.7872], [0.0, 1078.189, 279.6921], [0.0, 0.0, 1.0]],
    dtype=np.float32,
)
DOMAIN_CHOICES = ("author", "lab_ycbv", "lab_realsense")

# These objects have a sufficiently large projected footprint to anchor a
# camera view. Tiny/spherical objects remain in the layouts, but cannot be the
# sole reason a narrow-FOV lab camera points away from every useful target.
CAMERA_ANCHOR_IDS = {5, 8, 9, 10, 11, 19, 21, 25, 26, 27, 30, 31}
POSE_TARGET_IDS = tuple(range(22, 34))
SUBTLE_APPEARANCE_PROFILES = {
    24: {
        "name": "toothpaste_white_nuance",
        "probability": 0.50,
        "cycle": 2,
        "active_slots": (0,),
        "mode": "neutralize",
        "saturation_range": (0.06, 0.18),
        "value_range": (1.12, 1.28),
        "mix_range": (0.72, 0.88),
    },
    25: {
        "name": "full_egg_carton_kraft_nuance",
        "probability": 0.30,
        "cycle": 10,
        "active_slots": (0, 3, 7),
        "mode": "tint",
        "tint_rgb": (0.82, 0.76, 0.63),
        "mix_range": (0.18, 0.28),
    },
    26: {
        "name": "half_egg_carton_neutral_nuance",
        "probability": 0.30,
        "cycle": 10,
        "active_slots": (1, 5, 8),
        "mode": "tint",
        "tint_rgb": (0.65, 0.66, 0.62),
        "mix_range": (0.18, 0.28),
    },
    27: {
        "name": "apple_green_nuance",
        "probability": 0.15,
        "cycle": 20,
        "active_slots": (4, 10, 16),
        "mode": "tint",
        "tint_rgb": (0.18, 0.72, 0.10),
        "mix_range": (0.58, 0.72),
    },
}
PEAR_POSE_CYCLE = (
    "upright", "physics", "upright", "tilted", "upright",
    "upright", "upright", "physics", "upright", "tilted",
    "upright", "upright", "upright", "physics", "upright",
    "tilted", "upright", "upright", "upright", "upright",
)
PEAR_UPRIGHT50_LYING50_CYCLE = ("upright_fixed", "lying")
MIN_ANCHOR_SIDE = {
    "author": 30.0,
    "lab_ycbv": 28.0,
    "lab_realsense": 24.0,
}


def create_solid_material(name: str, rgba: list[float], roughness: float = 0.75):
    material = bproc.material.create(name)
    material.set_principled_shader_value("Base Color", rgba)
    material.set_principled_shader_value("Roughness", roughness)
    return material


def create_box(name, scale, location, material, rigidbody=False):
    obj = bproc.object.create_primitive("CUBE", scale=scale, location=location)
    obj.set_name(name)
    obj.replace_materials(material)
    if rigidbody:
        obj.enable_rigidbody(active=False, collision_shape="BOX", friction=0.85)
    return obj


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


def create_room(domain: str, seed: int, author_room: bool = False):
    is_lab = domain.startswith("lab_")
    if is_lab:
        floor_style, wall_style = "lab_table", "blue_white_wall"
    else:
        floor_style, wall_style = GENERAL_STYLES[seed % len(GENERAL_STYLES)]

    if is_lab:
        table_half_x, table_half_y = 0.64, 0.42
    elif author_room:
        table_half_x, table_half_y = 2.0, 2.0
    else:
        # The older general renderer used a broad floor and all 33 objects.
        # This larger physical support preserves that composition without intersections.
        table_half_x, table_half_y = 0.95, 0.64

    table = create_box(
        "physics_table",
        [table_half_x, table_half_y, 0.035],
        [0.0, 0.0, -0.035],
        create_texture_material(f"{domain}_table_mat", floor_style),
        rigidbody=True,
    )

    if is_lab:
        blue = create_solid_material("lab_blue_wall_mat", [0.012, 0.085, 0.25, 1.0], 0.68)
        off_white = create_solid_material("lab_white_wall_mat", [0.56, 0.57, 0.54, 1.0], 0.82)
        robot_dark = create_solid_material("lab_robot_dark", [0.018, 0.022, 0.027, 1.0], 0.48)
        edge_dark = create_solid_material("lab_table_edge", [0.025, 0.027, 0.026, 1.0], 0.75)
        tape_green = create_solid_material("lab_green_tape", [0.015, 0.24, 0.19, 1.0], 0.84)

        wall = create_box("lab_blue_wall", [1.35, 0.025, 0.34], [0.0, 0.72, 0.34], blue)
        create_box("lab_upper_wall", [1.35, 0.025, 0.45], [0.0, 0.72, 1.13], off_white)
        create_box("lab_robot_pedestal", [0.18, 0.12, 0.42], [0.0, 0.78, 0.45], robot_dark)

        # Black table rim and legs visible in both uploaded lab views.
        create_box("table_edge_front", [table_half_x, 0.012, 0.025], [0.0, -table_half_y, -0.035], edge_dark)
        create_box("table_edge_back", [table_half_x, 0.012, 0.025], [0.0, table_half_y, -0.035], edge_dark)
        create_box("table_edge_left", [0.012, table_half_y, 0.025], [-table_half_x, 0.0, -0.035], edge_dark)
        create_box("table_edge_right", [0.012, table_half_y, 0.025], [table_half_x, 0.0, -0.035], edge_dark)
        for index, (x, y) in enumerate(((-0.53, -0.31), (0.53, -0.31), (-0.53, 0.31), (0.53, 0.31))):
            create_box(f"table_leg_{index}", [0.028, 0.028, 0.35], [x, y, -0.39], edge_dark)

        # The green rectangular tape is a stable first-viewport cue in the rosbags.
        tape_z = 0.003
        tape_cx, tape_cy = 0.27, 0.055
        tape_hx, tape_hy, tape_w = 0.20, 0.245, 0.007
        create_box("green_tape_top", [tape_hx, tape_w, 0.0015], [tape_cx, tape_cy + tape_hy, tape_z], tape_green)
        create_box("green_tape_bottom", [tape_hx, tape_w, 0.0015], [tape_cx, tape_cy - tape_hy, tape_z], tape_green)
        create_box("green_tape_left", [tape_w, tape_hy, 0.0015], [tape_cx - tape_hx, tape_cy, tape_z], tape_green)
        create_box("green_tape_right", [tape_w, tape_hy, 0.0015], [tape_cx + tape_hx, tape_cy, tape_z], tape_green)

        for side in (-1.0, 1.0):
            arm = bproc.object.create_primitive(
                "CYLINDER",
                radius=0.105,
                depth=0.70,
                location=[side * 0.79, 0.48, 0.48],
                rotation=[0.0, math.radians(10.0 * side), 0.0],
            )
            arm.set_name(f"lab_robot_arm_{int(side)}")
            arm.replace_materials(create_solid_material(f"lab_robot_red_{int(side)}", [0.38, 0.018, 0.012, 1.0], 0.48))
            joint = bproc.object.create_primitive(
                "CYLINDER", radius=0.135, depth=0.19, location=[side * 0.75, 0.43, 0.25]
            )
            joint.set_name(f"lab_robot_joint_{int(side)}")
            joint.replace_materials(robot_dark)
    elif author_room:
        # Match BlenderProc4BOP's open textured room. Cameras are sampled
        # inside these boundaries, so low and oblique views retain a varied
        # background regardless of azimuth.
        room_material = create_texture_material(f"{domain}_room_mat", wall_style)
        wall_specs = (
            ([0.0, -2.0, 2.0], [math.radians(-90.0), 0.0, 0.0]),
            ([0.0, 2.0, 2.0], [math.radians(90.0), 0.0, 0.0]),
            ([2.0, 0.0, 2.0], [0.0, math.radians(-90.0), 0.0]),
            ([-2.0, 0.0, 2.0], [0.0, math.radians(90.0), 0.0]),
        )
        walls = []
        for index, (location, rotation) in enumerate(wall_specs):
            wall = bproc.object.create_primitive(
                "PLANE", size=4.0, location=location, rotation=rotation
            )
            wall.set_name(f"author_room_wall_{index}")
            wall.replace_materials(room_material)
            walls.append(wall)
        wall = walls[0]
    else:
        wall = bproc.object.create_primitive(
            "PLANE",
            size=3.0,
            location=[0.0, table_half_y + 0.02, 0.72],
            rotation=[math.radians(90.0), 0.0, 0.0],
        )
        wall.set_name("scene_back_wall")
        wall.replace_materials(create_texture_material(f"{domain}_wall_mat", wall_style))

    # Invisible rails keep long simulations on the table without changing RGB.
    rails = []
    rail_defs = (
        ([0.0, table_half_y + 0.015, 0.16], [table_half_x + 0.03, 0.015, 0.16]),
        ([0.0, -table_half_y - 0.015, 0.16], [table_half_x + 0.03, 0.015, 0.16]),
        ([table_half_x + 0.015, 0.0, 0.16], [0.015, table_half_y, 0.16]),
        ([-table_half_x - 0.015, 0.0, 0.16], [0.015, table_half_y, 0.16]),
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


def spawn_layout(objects, domain: str, author_layout: str = "spread") -> None:
    if domain == "author" and author_layout == "pile":
        bpy.context.scene.frame_set(0)

        def sample_pose(obj) -> None:
            # Exact position ranges used by BlenderProc's official YCBV
            # challenge renderer, followed by uniform SO(3) orientation.
            lower = np.random.uniform([-0.3, -0.3, 0.0], [-0.2, -0.2, 0.0])
            upper = np.random.uniform([0.2, 0.2, 0.4], [0.3, 0.3, 0.6])
            obj.set_location(np.random.uniform(lower, upper))
            obj.set_rotation_euler(bproc.sampler.uniformSO3())

        bproc.object.sample_poses(
            objects_to_sample=objects,
            sample_pose_func=sample_pose,
            max_tries=2000,
        )
        return

    columns = 7
    rows = int(math.ceil(len(objects) / columns))
    cells = []
    for index in range(len(objects)):
        col = index % columns
        row = index // columns
        if domain.startswith("lab_"):
            x_limits, y_limits = (-0.50, 0.50), (-0.31, 0.31)
        else:
            x_limits, y_limits = (-0.80, 0.80), (-0.50, 0.50)
        x = np.interp(col, [0, columns - 1], x_limits)
        y = np.interp(row, [0, max(rows - 1, 1)], y_limits)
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


def camera_intrinsics(args) -> tuple[np.ndarray, int, int]:
    if args.domain == "lab_realsense":
        return load_camera_profile(args.camera_profile)
    return YCBV_K.copy(), 640, 480


def sample_author_intrinsics(args) -> np.ndarray:
    """Sample a calibrated YCBV-like K while keeping Blender pixel aspect fixed."""
    base = YCBV_K if random.random() < args.uw_intrinsics_probability else YCBV_CMU_K
    focal_scale = random.uniform(args.focal_scale_min, args.focal_scale_max)
    focal = float(0.5 * (base[0, 0] + base[1, 1]) * focal_scale)
    cx = float(base[0, 2] + random.uniform(-args.principal_jitter_x, args.principal_jitter_x))
    cy = float(base[1, 2] + random.uniform(-args.principal_jitter_y, args.principal_jitter_y))
    return np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def set_frame_intrinsics(K: np.ndarray, width: int, height: int, frame: int) -> None:
    """Set and keyframe K so the BOP writer records the correct K per frame."""
    bproc.camera.set_intrinsics_from_K_matrix(K, width, height)
    camera_data = bpy.context.scene.camera.data
    camera_data.keyframe_insert(data_path="lens", frame=frame)
    camera_data.keyframe_insert(data_path="shift_x", frame=frame)
    camera_data.keyframe_insert(data_path="shift_y", frame=frame)


def randomize_author_materials(objects) -> None:
    """Apply the official YCBV randomization to the first object material."""
    for obj in objects:
        materials = obj.get_materials()
        if not materials:
            continue
        material = materials[0]
        material.set_principled_shader_value("Roughness", random.uniform(0.0, 1.0))
        material.set_principled_shader_value("Specular IOR Level", random.uniform(0.0, 1.0))


def apply_mild_object_domain_randomization(
    objects, probability: float, neutralize_probability: float
) -> None:
    """Apply texture-preserving colour/value variation to every object class."""
    for obj in objects:
        if object_category_id(obj) in SUBTLE_APPEARANCE_PROFILES:
            continue
        randomized_materials = []
        randomized_slots = 0
        neutralized_slots = 0
        for slot_index, base_material in enumerate(list(obj.blender_obj.data.materials)):
            if base_material is None or random.random() >= probability:
                randomized_materials.append(base_material)
                continue

            material = base_material.copy()
            material.name = f"{base_material.name}_mild_dr_{object_category_id(obj)}_{slot_index}"
            node_tree = material.node_tree
            if node_tree is None:
                randomized_materials.append(material)
                continue

            bsdf = next((node for node in node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                randomized_materials.append(material)
                continue

            base_color = bsdf.inputs["Base Color"]
            neutralize = random.random() < neutralize_probability
            if base_color.is_linked:
                old_link = base_color.links[0]
                source_socket = old_link.from_socket
                hue = node_tree.nodes.new("ShaderNodeHueSaturation")
                hue.label = "mild_object_domain_randomization"
                if neutralize:
                    hue.inputs["Hue"].default_value = 0.5
                    hue.inputs["Saturation"].default_value = random.uniform(0.08, 0.35)
                    hue.inputs["Value"].default_value = random.uniform(1.02, 1.30)
                    hue.inputs["Fac"].default_value = random.uniform(0.55, 0.82)
                else:
                    hue.inputs["Hue"].default_value = random.uniform(0.46, 0.54)
                    hue.inputs["Saturation"].default_value = random.uniform(0.72, 1.18)
                    hue.inputs["Value"].default_value = random.uniform(0.78, 1.12)
                    hue.inputs["Fac"].default_value = random.uniform(0.45, 0.78)
                node_tree.links.remove(old_link)
                node_tree.links.new(source_socket, hue.inputs["Color"])
                node_tree.links.new(hue.outputs["Color"], base_color)
            else:
                rgba = list(base_color.default_value)
                h, s, v = colorsys.rgb_to_hsv(*rgba[:3])
                if neutralize:
                    s = float(np.clip(s * random.uniform(0.08, 0.35), 0.0, 1.0))
                    v = float(np.clip(v * random.uniform(1.02, 1.30), 0.0, 1.0))
                else:
                    h = (h + random.uniform(-0.04, 0.04)) % 1.0
                    s = float(np.clip(s * random.uniform(0.72, 1.18), 0.0, 1.0))
                    v = float(np.clip(v * random.uniform(0.78, 1.12), 0.0, 1.0))
                r, g, b = colorsys.hsv_to_rgb(h, s, v)
                base_color.default_value = [r, g, b, rgba[3]]

            bsdf.inputs["Roughness"].default_value = random.uniform(0.25, 0.92)
            specular_name = "Specular IOR Level" if "Specular IOR Level" in bsdf.inputs else "Specular"
            bsdf.inputs[specular_name].default_value = random.uniform(0.15, 0.65)
            randomized_materials.append(material)
            randomized_slots += 1
            neutralized_slots += int(neutralize)

        material_slots = obj.blender_obj.data.materials
        while len(material_slots) < len(randomized_materials):
            material_slots.append(None)
        for slot_index, material in enumerate(randomized_materials):
            material_slots[slot_index] = material
        print(
            f"Object DR obj_id={object_category_id(obj)} randomized_material_slots="
            f"{randomized_slots}/{len(randomized_materials)} neutralized_slots={neutralized_slots}"
        )


def apply_subtle_appearance_profiles(
    objects, layout_offset: int, skip_ids: set[int] | None = None
) -> None:
    """Apply low-frequency, texture-preserving variants to selected classes."""
    skip_ids = skip_ids or set()
    for obj in objects:
        obj_id = object_category_id(obj)
        if obj_id in skip_ids:
            continue
        profile = SUBTLE_APPEARANCE_PROFILES.get(obj_id)
        if profile is None:
            continue
        profile_active = layout_offset % profile["cycle"] in profile["active_slots"]
        if not profile_active:
            print(f"Appearance profile obj_id={obj_id} variant=base")
            continue

        mix_factor = random.uniform(*profile["mix_range"])
        tint_rgb = profile.get("tint_rgb")
        updated_materials = []
        for slot_index, base_material in enumerate(list(obj.blender_obj.data.materials)):
            if base_material is None:
                updated_materials.append(None)
                continue
            material = base_material.copy()
            material.name = f"{base_material.name}_{profile['name']}_{slot_index}"
            node_tree = material.node_tree
            bsdf = (
                next((node for node in node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
                if node_tree is not None
                else None
            )
            if bsdf is not None:
                base_color = bsdf.inputs["Base Color"]
                if base_color.is_linked:
                    old_link = base_color.links[0]
                    source_socket = old_link.from_socket
                    node_tree.links.remove(old_link)
                    if profile["mode"] == "neutralize":
                        hue = node_tree.nodes.new("ShaderNodeHueSaturation")
                        hue.label = profile["name"]
                        hue.inputs["Hue"].default_value = 0.5
                        hue.inputs["Saturation"].default_value = random.uniform(
                            *profile["saturation_range"]
                        )
                        hue.inputs["Value"].default_value = random.uniform(
                            *profile["value_range"]
                        )
                        hue.inputs["Fac"].default_value = mix_factor
                        node_tree.links.new(source_socket, hue.inputs["Color"])
                        node_tree.links.new(hue.outputs["Color"], base_color)
                    else:
                        tint = node_tree.nodes.new("ShaderNodeRGB")
                        tint.label = profile["name"]
                        tint.outputs[0].default_value = [*tint_rgb, 1.0]
                        mix = node_tree.nodes.new("ShaderNodeMixRGB")
                        mix.label = profile["name"]
                        mix.blend_type = "MIX"
                        mix.inputs[0].default_value = mix_factor
                        node_tree.links.new(source_socket, mix.inputs[1])
                        node_tree.links.new(tint.outputs[0], mix.inputs[2])
                        node_tree.links.new(mix.outputs[0], base_color)
                else:
                    rgba = np.asarray(base_color.default_value, dtype=np.float64)
                    if profile["mode"] == "neutralize":
                        h, s, v = colorsys.rgb_to_hsv(*rgba[:3])
                        s *= random.uniform(*profile["saturation_range"])
                        v = float(np.clip(v * random.uniform(*profile["value_range"]), 0.0, 1.0))
                        neutral_rgb = np.asarray(colorsys.hsv_to_rgb(h, s, v))
                        rgb = (1.0 - mix_factor) * rgba[:3] + mix_factor * neutral_rgb
                    else:
                        rgb = (1.0 - mix_factor) * rgba[:3] + mix_factor * np.asarray(tint_rgb)
                    base_color.default_value = [*np.clip(rgb, 0.0, 1.0), rgba[3]]
                bsdf.inputs["Roughness"].default_value = random.uniform(0.55, 0.88)
            updated_materials.append(material)

        material_slots = obj.blender_obj.data.materials
        for slot_index, material in enumerate(updated_materials):
            material_slots[slot_index] = material
        print(
            f"Appearance profile obj_id={obj_id} variant={profile['name']} "
            f"mix={mix_factor:.3f}"
        )


def apply_toothpaste_two_sided_material(objects) -> None:
    """Make the tube's local +Z broad face white while preserving the other face."""
    toothpaste = next((obj for obj in objects if object_category_id(obj) == 24), None)
    if toothpaste is None:
        raise RuntimeError("Toothpaste object 24 is missing")

    updated_materials = []
    for slot_index, base_material in enumerate(list(toothpaste.blender_obj.data.materials)):
        if base_material is None:
            updated_materials.append(None)
            continue
        material = base_material.copy()
        material.name = f"{base_material.name}_toothpaste_two_sided_{slot_index}"
        node_tree = material.node_tree
        bsdf = (
            next((node for node in node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
            if node_tree is not None
            else None
        )
        if bsdf is None:
            updated_materials.append(material)
            continue

        base_color = bsdf.inputs["Base Color"]
        if not base_color.is_linked:
            raise RuntimeError("Toothpaste material has no texture-linked base color")
        old_link = base_color.links[0]
        source_socket = old_link.from_socket
        node_tree.links.remove(old_link)

        texcoord = node_tree.nodes.new("ShaderNodeTexCoord")
        texcoord.label = "toothpaste_uv"
        separate = node_tree.nodes.new("ShaderNodeSeparateXYZ")
        lower = node_tree.nodes.new("ShaderNodeMath")
        lower.operation = "GREATER_THAN"
        lower.inputs[1].default_value = 0.47
        upper = node_tree.nodes.new("ShaderNodeMath")
        upper.operation = "LESS_THAN"
        upper.inputs[1].default_value = 0.735
        mask = node_tree.nodes.new("ShaderNodeMath")
        mask.operation = "MULTIPLY"

        white = node_tree.nodes.new("ShaderNodeRGB")
        white.label = "real_white_back_face"
        white.outputs[0].default_value = [
            random.uniform(0.88, 0.98),
            random.uniform(0.88, 0.97),
            random.uniform(0.86, 0.95),
            1.0,
        ]
        retain_detail = node_tree.nodes.new("ShaderNodeMixRGB")
        retain_detail.blend_type = "MIX"
        retain_detail.inputs[0].default_value = random.uniform(0.86, 0.94)
        region_mix = node_tree.nodes.new("ShaderNodeMixRGB")
        region_mix.blend_type = "MIX"

        node_tree.links.new(texcoord.outputs["UV"], separate.inputs[0])
        node_tree.links.new(separate.outputs["Y"], lower.inputs[0])
        node_tree.links.new(separate.outputs["Y"], upper.inputs[0])
        node_tree.links.new(lower.outputs[0], mask.inputs[0])
        node_tree.links.new(upper.outputs[0], mask.inputs[1])
        node_tree.links.new(source_socket, retain_detail.inputs[1])
        node_tree.links.new(white.outputs[0], retain_detail.inputs[2])
        node_tree.links.new(mask.outputs[0], region_mix.inputs[0])
        node_tree.links.new(source_socket, region_mix.inputs[1])
        node_tree.links.new(retain_detail.outputs[0], region_mix.inputs[2])
        node_tree.links.new(region_mix.outputs[0], base_color)
        bsdf.inputs["Roughness"].default_value = random.uniform(0.62, 0.86)
        updated_materials.append(material)

    material_slots = toothpaste.blender_obj.data.materials
    for slot_index, material in enumerate(updated_materials):
        material_slots[slot_index] = material
    print("Toothpaste material variant=two_sided white_face=local_+Z")


def replace_toothpaste_texture(objects, texture_path: str) -> None:
    """Replace object 24's image while preserving its mesh, UV map, and material."""
    toothpaste = next((obj for obj in objects if object_category_id(obj) == 24), None)
    if toothpaste is None:
        raise RuntimeError("Toothpaste object 24 is missing")

    absolute_path = os.path.abspath(texture_path)
    if not os.path.isfile(absolute_path):
        raise FileNotFoundError(f"Toothpaste texture not found: {absolute_path}")
    replacement = bpy.data.images.load(absolute_path, check_existing=True)

    replaced = 0
    for material in toothpaste.blender_obj.data.materials:
        if material is None or material.node_tree is None:
            continue
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                node.image = replacement
                replaced += 1
    if replaced == 0:
        raise RuntimeError("Toothpaste material contains no image texture node")
    print(f"Toothpaste texture override={absolute_path} nodes={replaced}")


def make_lighting_schedule(num_images: int) -> list[str]:
    regimes = ["dim", "neutral", "bright", "directional"]
    schedule = [regimes[index % len(regimes)] for index in range(num_images)]
    random.shuffle(schedule)
    return schedule


def configure_varied_author_lighting(primary, fill, frame: int, regime: str) -> None:
    settings = {
        "dim": {"energy": (32.0, 68.0), "fill": (3.0, 12.0), "radius": (1.6, 2.5)},
        "neutral": {"energy": (70.0, 128.0), "fill": (10.0, 26.0), "radius": (1.1, 2.1)},
        "bright": {"energy": (140.0, 215.0), "fill": (18.0, 42.0), "radius": (1.0, 1.8)},
        "directional": {"energy": (88.0, 158.0), "fill": (5.0, 18.0), "radius": (0.18, 0.55)},
    }[regime]
    palettes = {
        "dim": ([1.0, 0.72, 0.52], [0.45, 0.58, 0.82]),
        "neutral": ([1.0, 0.94, 0.84], [0.72, 0.82, 1.0]),
        "bright": ([0.82, 0.91, 1.0], [1.0, 0.78, 0.62]),
        "directional": ([1.0, 0.82, 0.62], [0.42, 0.60, 1.0]),
    }[regime]

    primary.set_location(
        np.random.uniform([-1.25, -1.10, 0.65], [1.25, 1.10, 2.25]).tolist(),
        frame=frame,
    )
    primary.set_energy(random.uniform(*settings["energy"]), frame=frame)
    primary.set_radius(random.uniform(*settings["radius"]), frame=frame)
    primary.set_color(palettes[0], frame=frame)

    fill.set_location(
        np.random.uniform([-1.5, -1.4, 0.35], [1.5, 1.4, 1.8]).tolist(),
        frame=frame,
    )
    fill.set_energy(random.uniform(*settings["fill"]), frame=frame)
    fill.set_radius(random.uniform(0.25, 1.2), frame=frame)
    fill.set_color(palettes[1], frame=frame)


def sample_camera(domain: str, target: np.ndarray, view_kind: str = "legacy") -> np.ndarray:
    if domain == "lab_realsense":
        # Same field of view as the lab bags, but close enough for the object
        # scale observed on the real table instead of the tiny-object failure.
        if random.random() < 0.68:
            location = np.array(
                [random.uniform(-0.14, 0.14), random.uniform(-0.94, -0.72), random.uniform(0.88, 1.14)],
                dtype=np.float32,
            )
        else:
            location = np.array(
                [random.uniform(-0.12, 0.12), random.uniform(-1.12, -0.90), random.uniform(0.60, 0.78)],
                dtype=np.float32,
            )
        inplane_limit = math.radians(2.0)
        return look_at(target, location, inplane_limit)

    if domain == "lab_ycbv":
        # Narrow YCBV optics need a larger distance to retain the lab table
        # framing while preserving author-like apparent object sizes.
        location = np.array(
            [random.uniform(-0.22, 0.22), random.uniform(-2.05, -1.65), random.uniform(1.55, 2.05)],
            dtype=np.float32,
        )
        return look_at(target, location, math.radians(3.0))

    if view_kind in {"global", "medium", "close", "target_close"}:
        radius_ranges = {
            "global": (0.88, 1.24),
            "medium": (0.61, 0.90),
            "close": (0.40, 0.62),
            # The custom targets include objects as small as the golf ball.
            # Sampling closer and validating projected area gives every class
            # a comparable source-image footprint before the GDRN crop.
            "target_close": (0.12, 1.40),
        }
        radius_min, radius_max = radius_ranges[view_kind]
        location = np.asarray(
            bproc.sampler.shell(
                center=target.tolist(),
                radius_min=radius_min,
                radius_max=radius_max,
                elevation_min=5.0 if view_kind not in {"close", "target_close"} else 12.0,
                elevation_max=89.0,
                uniform_volume=False,
            ),
            dtype=np.float32,
        )
        return look_at(target, location, math.pi / 4.0)

    # Legacy author-like domain: retain the previous distance/elevation ranges,
    # but use only the front hemisphere so the backdrop stays behind objects.
    azimuth = random.uniform(-0.78 * math.pi, -0.22 * math.pi)
    elevation = random.uniform(math.radians(35.0), math.radians(66.0))
    distance = random.uniform(1.20, 1.75)
    inplane_limit = math.radians(7.0)
    location = np.array(
        [
            distance * math.cos(elevation) * math.cos(azimuth),
            distance * math.cos(elevation) * math.sin(azimuth) - 0.15,
            distance * math.sin(elevation),
        ],
        dtype=np.float32,
    )
    return look_at(target, location, inplane_limit)


def object_category_id(obj) -> int:
    return int(obj.get_cp("category_id"))


def choose_open_pile_position(targets, selected_obj) -> tuple[float, float]:
    """Choose a pile-level XY position with maximum approximate clearance."""
    obstacles = []
    for obj in targets:
        if obj is selected_obj:
            continue
        corners = np.asarray(obj.get_bound_box(), dtype=np.float64)
        center = np.mean(corners[:, :2], axis=0)
        radius = 0.5 * float(np.linalg.norm(np.ptp(corners[:, :2], axis=0)))
        obstacles.append((center, min(radius, 0.12)))

    candidates = np.random.uniform([-0.22, -0.22], [0.22, 0.22], size=(128, 2))

    selected_corners = np.asarray(selected_obj.get_bound_box(), dtype=np.float64)
    selected_radius = min(
        0.12, 0.5 * float(np.linalg.norm(np.ptp(selected_corners[:, :2], axis=0)))
    )
    return tuple(
        max(
            candidates,
            key=lambda candidate: min(
                np.linalg.norm(candidate - center) - selected_radius - radius
                for center, radius in obstacles
            ),
        )
    )


def apply_pear_pose_profile(targets, mode: str) -> None:
    """Inject controlled pear poses without changing the model frame."""
    if mode == "physics":
        print("Pear pose mode=physics")
        return

    pear = next((obj for obj in targets if object_category_id(obj) == 30), None)
    if pear is None:
        raise RuntimeError("Pear object 30 is missing from the pose profile")

    if mode == "upright_fixed":
        semantic_axis = Vector((0.0, 0.0, 1.0))
        tilt = 0.0
    elif mode == "lying":
        heading = random.uniform(0.0, 2.0 * math.pi)
        semantic_axis = Vector((math.cos(heading), math.sin(heading), 0.0))
        tilt = math.radians(90.0)
    elif mode == "upright":
        tilt = random.uniform(0.0, math.radians(12.0))
    elif mode == "tilted":
        tilt = random.uniform(math.radians(12.0), math.radians(45.0))
    else:
        raise ValueError(f"Unknown pear pose mode: {mode}")

    if mode not in ("upright_fixed", "lying"):
        tilt_azimuth = random.uniform(0.0, 2.0 * math.pi)
        semantic_axis = Vector(
            (
                math.sin(tilt) * math.cos(tilt_azimuth),
                math.sin(tilt) * math.sin(tilt_azimuth),
                math.cos(tilt),
            )
        )
    # The pear mesh's long, semantic-up axis is local +Y.
    align_rotation = Vector((0.0, 1.0, 0.0)).rotation_difference(semantic_axis)
    axial_rotation = Quaternion(semantic_axis, random.uniform(0.0, 2.0 * math.pi))
    pear.set_rotation_euler((axial_rotation @ align_rotation).to_euler())

    x, y = choose_open_pile_position(targets, pear)
    pear.set_location([x, y, 0.0])
    bpy.context.view_layer.update()
    minimum_z = float(np.min(np.asarray(pear.get_bound_box(), dtype=np.float64)[:, 2]))
    pear.set_location([x, y, 0.002 - minimum_z])
    bpy.context.view_layer.update()
    print(
        f"Pear pose mode={mode} tilt_deg={math.degrees(tilt):.2f} "
        f"position=({x:.3f},{y:.3f})"
    )


def orient_toothpaste_face_up(targets, local_z_sign: float, face_name: str) -> None:
    """Expose one broad toothpaste face at a clear pile-level position."""
    toothpaste = next((obj for obj in targets if object_category_id(obj) == 24), None)
    if toothpaste is None:
        raise RuntimeError("Toothpaste object 24 is missing")

    rotation = toothpaste.blender_obj.rotation_euler.to_quaternion()
    face_normal = (rotation @ Vector((0.0, 0.0, local_z_sign))).normalized()
    flipped = face_normal.z < 0.0
    if flipped:
        rotation = rotation @ Quaternion(Vector((1.0, 0.0, 0.0)), math.pi)
        toothpaste.set_rotation_euler(rotation.to_euler())
        bpy.context.view_layer.update()

    x, y = choose_open_pile_position(targets, toothpaste)
    location = np.asarray([x, y, 0.0], dtype=np.float64)
    minimum_z = float(np.min(np.asarray(toothpaste.get_bound_box(), dtype=np.float64)[:, 2]))
    location[2] += 0.002 - minimum_z
    toothpaste.set_location(location.tolist())
    bpy.context.view_layer.update()
    final_normal = (
        toothpaste.blender_obj.rotation_euler.to_quaternion()
        @ Vector((0.0, 0.0, local_z_sign))
    ).normalized()
    print(
        f"Toothpaste {face_name}-face pose flipped={int(flipped)} "
        f"normal=({final_normal.x:.3f},{final_normal.y:.3f},{final_normal.z:.3f}) "
        f"position=({x:.3f},{y:.3f})"
    )


def orient_toothpaste_white_face_up(targets) -> None:
    orient_toothpaste_face_up(targets, 1.0, "white")


def orient_toothpaste_colored_face_up(targets) -> None:
    orient_toothpaste_face_up(targets, -1.0, "colored")


def toothpaste_facing_cosine(
    toothpaste, camera_to_world: np.ndarray, local_z_sign: float
) -> float:
    face_normal = (
        toothpaste.blender_obj.rotation_euler.to_quaternion()
        @ Vector((0.0, 0.0, local_z_sign))
    ).normalized()
    camera_location = Vector(np.asarray(camera_to_world, dtype=np.float64)[:3, 3])
    to_camera = (camera_location - toothpaste.blender_obj.matrix_world.translation).normalized()
    return float(face_normal.dot(to_camera))


def toothpaste_white_facing_cosine(toothpaste, camera_to_world: np.ndarray) -> float:
    return toothpaste_facing_cosine(toothpaste, camera_to_world, 1.0)


def toothpaste_colored_facing_cosine(toothpaste, camera_to_world: np.ndarray) -> float:
    return toothpaste_facing_cosine(toothpaste, camera_to_world, -1.0)


def projected_bbox_size(
    obj,
    camera_to_world: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
) -> tuple[float, float]:
    """Return the clipped projected bbox size for an object's world bbox."""
    corners = np.asarray(obj.get_bound_box(), dtype=np.float64)
    corners_h = np.concatenate(
        [corners, np.ones((corners.shape[0], 1), dtype=np.float64)], axis=1
    )
    world_to_camera = np.linalg.inv(np.asarray(camera_to_world, dtype=np.float64))
    camera_points = (world_to_camera @ corners_h.T).T[:, :3]

    # Blender cameras look along local -Z; image Y points down.
    depth = -camera_points[:, 2]
    valid = depth > 1e-4
    if np.count_nonzero(valid) < 2:
        return 0.0, 0.0
    camera_points = camera_points[valid]
    depth = depth[valid]
    u = K[0, 0] * camera_points[:, 0] / depth + K[0, 2]
    v = K[1, 1] * (-camera_points[:, 1]) / depth + K[1, 2]
    x0 = float(np.clip(np.min(u), 0.0, width - 1.0))
    x1 = float(np.clip(np.max(u), 0.0, width - 1.0))
    y0 = float(np.clip(np.min(v), 0.0, height - 1.0))
    y1 = float(np.clip(np.max(v), 0.0, height - 1.0))
    return max(0.0, x1 - x0), max(0.0, y1 - y0)


def sample_valid_camera(
    domain: str,
    targets,
    K: np.ndarray,
    width: int,
    height: int,
    author_camera: str = "legacy",
    target_anchor_id: int | None = None,
    required_anchor_id: int | None = None,
    require_toothpaste_white_face: bool = False,
    require_toothpaste_colored_face: bool = False,
    toothpaste_white_min_cosine: float = 0.35,
    toothpaste_colored_min_cosine: float = 0.35,
    max_attempts: int = 64,
) -> tuple[np.ndarray, int, tuple[float, float], str]:
    """Sample a camera whose anchor object is usefully visible in-frame."""
    if author_camera == "target_close":
        if target_anchor_id not in POSE_TARGET_IDS:
            raise ValueError(f"invalid target close anchor: {target_anchor_id}")
        anchors = [obj for obj in targets if object_category_id(obj) == target_anchor_id]
    elif required_anchor_id is not None:
        anchors = [obj for obj in targets if object_category_id(obj) == required_anchor_id]
    else:
        anchors = [obj for obj in targets if object_category_id(obj) in CAMERA_ANCHOR_IDS]
    if not anchors:
        anchors = list(targets)
    minimum_side = MIN_ANCHOR_SIDE[domain]

    if domain == "author" and author_camera == "target_close":
        view_kind = "target_close"
    elif domain == "author" and author_camera == "pile_close":
        view_kind = "medium"
    elif domain == "author" and author_camera == "pile_far":
        view_kind = "global"
    elif domain == "author" and author_camera == "pile":
        view_kind = random.choices(["global", "medium"], weights=[0.50, 0.50], k=1)[0]
    elif domain == "author" and author_camera == "mixed":
        view_kind = random.choices(
            ["global", "medium", "close"], weights=[0.35, 0.35, 0.30], k=1
        )[0]
    else:
        view_kind = "legacy"

    for _ in range(max_attempts):
        anchor = random.choice(anchors)
        if view_kind in {"global", "medium"}:
            # Both distance regimes look at the same kind of pile-level POI;
            # only the sampled camera radius changes.
            poi_objects = random.sample(list(targets), min(10, len(targets)))
            pile_target = np.asarray(bproc.object.compute_poi(poi_objects), dtype=np.float32)
            if required_anchor_id is not None:
                anchor_target = np.asarray(anchor.get_location(), dtype=np.float32)
                target = 0.72 * anchor_target + 0.28 * pile_target
            else:
                target = pile_target
        else:
            target = np.asarray(anchor.get_location(), dtype=np.float32)
            target += np.random.uniform([-0.025, -0.025, 0.005], [0.025, 0.025, 0.05])
        camera_pose = sample_camera(domain, target, view_kind)
        bbox_size = projected_bbox_size(anchor, camera_pose, K, width, height)
        bbox_area_fraction = bbox_size[0] * bbox_size[1] / float(width * height)
        closeup_not_clipped = (
            view_kind not in {"close", "target_close"}
            or (
                bbox_size[0] <= 0.90 * width
                and bbox_size[1] <= 0.90 * height
                and bbox_size[0] * bbox_size[1] <= 0.50 * width * height
            )
        )
        target_close_area_valid = (
            view_kind != "target_close" or 0.34 <= bbox_area_fraction <= 0.48
        )
        white_face_valid = (
            not require_toothpaste_white_face
            or toothpaste_white_facing_cosine(anchor, camera_pose)
            >= toothpaste_white_min_cosine
        )
        colored_face_valid = (
            not require_toothpaste_colored_face
            or toothpaste_colored_facing_cosine(anchor, camera_pose)
            >= toothpaste_colored_min_cosine
        )
        if (
            min(bbox_size) >= minimum_side
            and closeup_not_clipped
            and target_close_area_valid
            and white_face_valid
            and colored_face_valid
        ):
            return camera_pose, object_category_id(anchor), bbox_size, view_kind

    # Deterministic fallback: point directly at the anchor with the largest
    # projected clipped bbox among a final set of candidate views.
    best = None
    fallback_attempts = 32 if view_kind == "target_close" else 1
    for anchor in anchors:
        for _ in range(fallback_attempts):
            target = np.asarray(anchor.get_location(), dtype=np.float32)
            camera_pose = sample_camera(domain, target, view_kind)
            if (
                require_toothpaste_white_face
                and toothpaste_white_facing_cosine(anchor, camera_pose)
                < toothpaste_white_min_cosine
            ):
                continue
            if (
                require_toothpaste_colored_face
                and toothpaste_colored_facing_cosine(anchor, camera_pose)
                < toothpaste_colored_min_cosine
            ):
                continue
            bbox_size = projected_bbox_size(anchor, camera_pose, K, width, height)
            bbox_area_fraction = bbox_size[0] * bbox_size[1] / float(width * height)
            unclipped = bbox_size[0] <= 0.90 * width and bbox_size[1] <= 0.90 * height
            if view_kind == "target_close" and unclipped and bbox_area_fraction <= 0.50:
                score = 1.0 - abs(bbox_area_fraction - 0.41)
            else:
                score = min(bbox_size) / max(width, height)
            if best is None or score > best[0]:
                best = (score, camera_pose, object_category_id(anchor), bbox_size)
    if best is None or best[0] <= 0.0:
        raise RuntimeError("Could not sample a camera with the required visible anchor face")
    return best[1], best[2], best[3], view_kind


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bop-root", default="datasets/BOP_DATASETS")
    parser.add_argument("--ycbv-root", default="datasets/BOP_DATASETS/ycbv")
    parser.add_argument("--orange-model-path", default="datasets/BOP_DATASETS/ycb_custom_centered/models/obj_000017.obj")
    parser.add_argument("--extra-models-dir", default="datasets/BOP_DATASETS/ycbv_extra_objects_textured/models")
    parser.add_argument("--fruit-models-dir", default="datasets/BOP_DATASETS/ycbv_fruit_objects_textured/models")
    parser.add_argument("--camera-profile", default="configs/camera/camera_profile_realsense_lab.json")
    parser.add_argument("--dataset-name", default="ycbv33_multidomain_physics_50000")
    parser.add_argument("--domain", choices=DOMAIN_CHOICES, default="author")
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
    parser.add_argument("--author-layout", choices=("spread", "pile"), default="spread")
    parser.add_argument(
        "--author-camera",
        choices=("legacy", "mixed", "pile", "pile_close", "pile_far", "pile_mix70", "target_close"),
        default="legacy",
    )
    parser.add_argument("--target-anchor-offset", type=int, default=0)
    parser.add_argument("--intrinsics-mode", choices=("fixed", "author_random"), default="fixed")
    parser.add_argument("--focal-scale-min", type=float, default=0.82)
    parser.add_argument("--focal-scale-max", type=float, default=1.18)
    parser.add_argument("--principal-jitter-x", type=float, default=16.0)
    parser.add_argument("--principal-jitter-y", type=float, default=12.0)
    parser.add_argument("--uw-intrinsics-probability", type=float, default=0.70)
    parser.add_argument("--author-material-randomization", action="store_true")
    parser.add_argument("--author-lighting", choices=("legacy", "varied"), default="legacy")
    parser.add_argument("--disable-custom-color-variants", action="store_true")
    parser.add_argument("--object-domain-randomization", action="store_true")
    parser.add_argument("--object-dr-probability", type=float, default=0.65)
    parser.add_argument("--object-neutralize-probability", type=float, default=0.25)
    parser.add_argument("--toothpaste-two-sided-material", action="store_true")
    parser.add_argument("--toothpaste-texture-path")
    parser.add_argument("--toothpaste-white-focus", action="store_true")
    parser.add_argument("--toothpaste-white-layout-cycle", type=int, default=10)
    parser.add_argument("--toothpaste-white-layout-count", type=int, default=7)
    parser.add_argument("--toothpaste-white-min-cosine", type=float, default=0.35)
    parser.add_argument("--toothpaste-colored-focus", action="store_true")
    parser.add_argument("--toothpaste-colored-layout-cycle", type=int, default=10)
    parser.add_argument("--toothpaste-colored-layout-count", type=int, default=7)
    parser.add_argument("--toothpaste-colored-min-cosine", type=float, default=0.35)
    parser.add_argument("--balanced-pear-poses", action="store_true")
    parser.add_argument("--no-upright-pear-anchor", action="store_true")
    parser.add_argument(
        "--pear-pose-profile",
        choices=("legacy70", "upright50_lying50"),
        default="legacy70",
    )
    parser.add_argument("--layout-offset", type=int, default=0)
    args = parser.parse_args()

    if args.num_images % args.views_per_layout != 0:
        raise ValueError("--num-images must be divisible by --views-per-layout")
    if not 0 <= args.toothpaste_white_layout_count <= args.toothpaste_white_layout_cycle:
        raise ValueError("invalid toothpaste white layout count/cycle")
    if not 0 <= args.toothpaste_colored_layout_count <= args.toothpaste_colored_layout_cycle:
        raise ValueError("invalid toothpaste colored layout count/cycle")
    if args.toothpaste_white_focus and args.toothpaste_colored_focus:
        raise ValueError("white and colored toothpaste focus are mutually exclusive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    bproc.init()
    # Preserve texture colour under Blender 4.2/AgX instead of clipping bright surfaces.
    bpy.context.scene.view_settings.exposure = -0.65
    bpy.context.scene.view_settings.gamma = 1.0
    if args.gpu_only:
        bproc.renderer.set_render_devices(desired_gpu_device_type="OPTIX", desired_gpu_ids=[0])
    bproc.renderer.set_max_amount_of_samples(args.render_samples)

    K, width, height = camera_intrinsics(args)
    bproc.camera.set_resolution(width, height)
    bproc.camera.set_intrinsics_from_K_matrix(K, width, height)

    targets, extra_objs, fruit_objs = load_target_objects(args)
    if args.toothpaste_texture_path:
        replace_toothpaste_texture(targets, args.toothpaste_texture_path)
    if not args.disable_custom_color_variants:
        extra_cache = build_variant_cache(extra_objs, EXTRA_COLOR_VARIANTS)
        fruit_cache = build_variant_cache(fruit_objs, FRUIT_COLOR_VARIANTS)
        for obj in extra_objs:
            randomize_object_appearance(obj, extra_cache)
        for obj in fruit_objs:
            randomize_object_appearance(obj, fruit_cache)

    if args.domain == "author" and args.author_material_randomization:
        randomize_author_materials(targets)
    if args.domain == "author" and args.object_domain_randomization:
        apply_mild_object_domain_randomization(
            targets, args.object_dr_probability, args.object_neutralize_probability
        )
        apply_subtle_appearance_profiles(
            targets,
            args.layout_offset,
            skip_ids={24}
            if args.toothpaste_two_sided_material or args.toothpaste_colored_focus
            else None,
        )
    if args.toothpaste_two_sided_material:
        apply_toothpaste_two_sided_material(targets)

    create_room(
        args.domain,
        args.seed,
        author_room=args.domain == "author" and args.author_layout == "pile",
    )

    light = bproc.types.Light()
    light.set_type("AREA")
    light.set_radius(1.45)
    fill_light = bproc.types.Light()
    fill_light.set_type("POINT")
    fill_light.set_energy(0.0)
    lighting_schedule = make_lighting_schedule(args.num_images)

    poses_by_object = {obj: [] for obj in targets}
    pear_modes = []
    toothpaste_white_modes = []
    toothpaste_colored_modes = []
    layout_count = args.num_images // args.views_per_layout
    for layout_index in range(layout_count):
        print(f"Physics layout {layout_index + 1}/{layout_count}")
        spawn_layout(list(targets), args.domain, args.author_layout)
        bproc.object.simulate_physics_and_fix_final_poses(
            min_simulation_time=args.physics_min_time,
            max_simulation_time=args.physics_max_time,
            check_object_interval=1.0,
            object_stopped_location_threshold=0.008,
            object_stopped_rotation_threshold=0.08,
            substeps_per_frame=16,
            solver_iters=24,
        )
        pear_mode = "physics"
        if args.balanced_pear_poses:
            pose_cycle = (
                PEAR_UPRIGHT50_LYING50_CYCLE
                if args.pear_pose_profile == "upright50_lying50"
                else PEAR_POSE_CYCLE
            )
            pear_mode = pose_cycle[(args.layout_offset + layout_index) % len(pose_cycle)]
            apply_pear_pose_profile(targets, pear_mode)
        pear_modes.append(pear_mode)
        toothpaste_white_mode = (
            args.toothpaste_white_focus
            and (args.layout_offset + layout_index) % args.toothpaste_white_layout_cycle
            < args.toothpaste_white_layout_count
        )
        if toothpaste_white_mode:
            orient_toothpaste_white_face_up(targets)
        toothpaste_white_modes.append(toothpaste_white_mode)
        toothpaste_colored_mode = (
            args.toothpaste_colored_focus
            and (args.layout_offset + layout_index) % args.toothpaste_colored_layout_cycle
            < args.toothpaste_colored_layout_count
        )
        if toothpaste_colored_mode:
            orient_toothpaste_colored_face_up(targets)
        toothpaste_colored_modes.append(toothpaste_colored_mode)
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
            bpy.context.scene.frame_set(frame)
            frame_K = (
                sample_author_intrinsics(args)
                if args.domain == "author" and args.intrinsics_mode == "author_random"
                else K
            )
            set_frame_intrinsics(frame_K, width, height, frame)
            target_anchor_id = None
            if args.domain == "author" and args.author_camera == "target_close":
                target_anchor_id = POSE_TARGET_IDS[(args.target_anchor_offset + frame) % len(POSE_TARGET_IDS)]
            camera_mode = args.author_camera
            if args.domain == "author" and args.author_camera == "pile_mix70":
                camera_cycle_index = (
                    args.layout_offset * args.views_per_layout + frame
                ) % 10
                camera_mode = "pile_close" if camera_cycle_index < 7 else "pile_far"
            camera_pose, anchor_id, anchor_bbox, view_kind = sample_valid_camera(
                args.domain,
                targets,
                frame_K,
                width,
                height,
                camera_mode,
                target_anchor_id=target_anchor_id,
                required_anchor_id=(
                    24
                    if toothpaste_white_modes[layout_index]
                    or toothpaste_colored_modes[layout_index]
                    else (
                        30
                        if args.balanced_pear_poses
                        and pear_modes[layout_index] != "physics"
                        and not args.no_upright_pear_anchor
                        else None
                    )
                ),
                require_toothpaste_white_face=toothpaste_white_modes[layout_index],
                toothpaste_white_min_cosine=args.toothpaste_white_min_cosine,
                require_toothpaste_colored_face=toothpaste_colored_modes[layout_index],
                toothpaste_colored_min_cosine=args.toothpaste_colored_min_cosine,
            )
            print(
                f"Camera frame={frame} kind={view_kind} anchor={anchor_id} "
                f"projected_bbox={anchor_bbox[0]:.1f}x{anchor_bbox[1]:.1f} "
                f"K=({frame_K[0, 0]:.2f},{frame_K[1, 1]:.2f},"
                f"{frame_K[0, 2]:.2f},{frame_K[1, 2]:.2f})"
            )
            bproc.camera.add_camera_pose(camera_pose, frame=frame)
            if args.domain == "author" and args.author_lighting == "varied":
                lighting_regime = lighting_schedule[frame]
                configure_varied_author_lighting(light, fill_light, frame, lighting_regime)
                print(f"Lighting frame={frame} regime={lighting_regime}")
            elif args.domain.startswith("lab_"):
                light.set_location(
                    [random.uniform(-0.30, 0.30), random.uniform(-0.18, 0.22), random.uniform(1.35, 1.75)],
                    frame=frame,
                )
                light.set_energy(random.uniform(65.0, 145.0), frame=frame)
            else:
                light.set_location(
                    np.random.uniform([-0.9, -0.8, 0.8], [0.9, 0.8, 2.2]).tolist(),
                    frame=frame,
                )
                light.set_energy(random.uniform(120.0, 360.0), frame=frame)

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
