#!/usr/bin/env python3
import blenderproc as bproc

"""Render YCBV21 + orange + extra objects as BOP train_pbr data.

The goal is to mimic the dense YCBV train_pbr style while extending the object
set to 30 classes. Object coordinate frames are kept untouched so GT poses,
projected hulls, xyz_crop generation, and GDRN training use the same mesh frame.
This variant extends the set further with fruit objects 27-30.
"""

FRUIT_OBJECTS = {
    27: "027_apple",
    28: "028_lemon",
    29: "029_strawberry",
    30: "030_pear",
    31: "031_peach",
    32: "032_plum",
    33: "033_golf_ball",
}


DEFAULT_APPEARANCE_PROB = 0.65


EXTRA_COLOR_VARIANTS = {
    23: [],
    24: [],
    25: [],
    26: [
        {"name": "half_egg_carton_default", "rgb": [1.0, 1.0, 1.0], "roughness": 0.80, "mix_factor": 0.0, "weight": 0.65},
        {"name": "half_egg_carton_kraft", "rgb": [0.90, 0.85, 0.73], "roughness": 0.82, "mix_factor": 0.12, "weight": 0.20},
        {"name": "half_egg_carton_grey", "rgb": [0.85, 0.85, 0.85], "roughness": 0.84, "mix_factor": 0.10, "weight": 0.15},
    ],
}


FRUIT_COLOR_VARIANTS = {
    27: [],
    28: [],
    29: [],
    30: [],
    31: [],
    32: [],
    33: [],
}

import argparse
import math
import os
import random
from copy import deepcopy

import bmesh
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


EXTRA_OBJECTS = {
    23: "023_toothbrush",
    24: "024_toothpaste",
    25: "025_egg_carton",
    26: "026_half_egg_carton",
}


def look_at(origin: np.ndarray, camera_location: np.ndarray) -> np.ndarray:
    rotation = bproc.camera.rotation_from_forward_vec(
        origin - camera_location,
        inplane_rot=random.uniform(-0.08, 0.08),
    )
    return bproc.math.build_transformation_mat(camera_location, rotation)


def grid_positions(num_objects: int, spacing: float) -> list[np.ndarray]:
    cols = 7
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
    elif style == "lab_table":
        noise = rng.normal(0.0, 0.035, (size, size, 1))
        rgb = np.array([0.52, 0.55, 0.52]) + noise
        for _ in range(80):
            x0 = rng.integers(0, size)
            y0 = rng.integers(0, size)
            length = rng.integers(20, 150)
            angle = rng.uniform(-0.25, 0.25)
            xs = np.arange(length)
            ys = (y0 + angle * xs).astype(np.int32)
            xs = x0 + xs
            valid = (xs >= 0) & (xs < size) & (ys >= 0) & (ys < size)
            rgb[ys[valid], xs[valid]] *= rng.uniform(0.60, 0.85)
        stripe = (np.abs(xx - int(size * 0.22)) < 5) | (np.abs(yy - int(size * 0.72)) < 5)
        rgb[stripe] = [0.04, 0.36, 0.31]
    elif style == "blue_white_wall":
        split = int(size * 0.50)
        noise = rng.normal(0.0, 0.025, (size, size, 1))
        rgb = np.zeros((size, size, 3), dtype=np.float32)
        rgb[:split] = np.array([0.76, 0.77, 0.73]) + noise[:split]
        rgb[split:] = np.array([0.02, 0.18, 0.43]) + noise[split:]
        for _ in range(50):
            x0 = rng.integers(0, size)
            y0 = rng.integers(0, split)
            length = rng.integers(30, 180)
            xs = np.arange(length) + x0
            ys = (y0 + rng.uniform(-0.12, 0.12) * np.arange(length)).astype(np.int32)
            valid = (xs >= 0) & (xs < size) & (ys >= 0) & (ys < size)
            rgb[ys[valid], xs[valid]] *= rng.uniform(0.55, 0.80)
    elif style == "wood":
        grain = 0.12 * np.sin(xx / 13.0 + 0.8 * np.sin(yy / 31.0))[..., None]
        noise = rng.normal(0.0, 0.035, (size, size, 1))
        rgb = np.array([0.50, 0.32, 0.18]) + grain + noise
    elif style == "concrete":
        low_freq = 0.08 * np.sin(xx / 41.0)[..., None] + 0.06 * np.cos(yy / 57.0)[..., None]
        noise = rng.normal(0.0, 0.055, (size, size, 1))
        rgb = np.array([0.46, 0.47, 0.45]) + low_freq + noise
    elif style == "paper":
        noise = rng.normal(0.0, 0.025, (size, size, 1))
        rgb = np.array([0.77, 0.76, 0.70]) + noise
        fold = np.abs(xx - yy * 0.55 - size * 0.25) < 2
        rgb[fold] *= 0.72
    elif style == "dark_mat":
        noise = rng.normal(0.0, 0.035, (size, size, 1))
        rgb = np.array([0.13, 0.14, 0.13]) + noise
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



def duplicate_material_with_tint(base_material, tint_rgb, roughness=None, mix_factor=0.65, variant_name="variant"):
    new_mat = base_material.copy()
    new_mat.name = f"{base_material.name}_{variant_name}"
    node_tree = new_mat.node_tree
    if node_tree is None:
        return new_mat

    bsdf = None
    for node in node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            bsdf = node
            break
    if bsdf is None:
        return new_mat

    tint_node = node_tree.nodes.new("ShaderNodeRGB")
    tint_node.label = "fruit_tint"
    tint_node.outputs[0].default_value = [float(tint_rgb[0]), float(tint_rgb[1]), float(tint_rgb[2]), 1.0]

    if bsdf.inputs["Base Color"].is_linked:
        old_link = bsdf.inputs["Base Color"].links[0]
        source_socket = old_link.from_socket
        mix_node = node_tree.nodes.new("ShaderNodeMixRGB")
        mix_node.blend_type = "MIX"
        mix_node.inputs[0].default_value = float(mix_factor)
        node_tree.links.remove(old_link)
        node_tree.links.new(source_socket, mix_node.inputs[1])
        node_tree.links.new(tint_node.outputs[0], mix_node.inputs[2])
        node_tree.links.new(mix_node.outputs[0], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = [float(tint_rgb[0]), float(tint_rgb[1]), float(tint_rgb[2]), 1.0]

    if roughness is not None:
        bsdf.inputs["Roughness"].default_value = float(roughness)
    return new_mat


def force_opaque_materials(obj):
    materials = list(obj.blender_obj.data.materials)
    for mat in materials:
        if mat is None:
            continue
        try:
            mat.blend_method = "OPAQUE"
        except Exception:
            pass
        try:
            mat.shadow_method = "OPAQUE"
        except Exception:
            pass
        node_tree = getattr(mat, "node_tree", None)
        if node_tree is None:
            continue
        for node in node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                try:
                    node.inputs["Alpha"].default_value = 1.0
                except Exception:
                    pass


def build_variant_cache(objects, variant_specs):
    cache = {}
    for obj in objects:
        obj_id = int(obj.get_cp("category_id"))
        variants = variant_specs.get(obj_id, [])
        if not variants:
            continue
        base_mats = list(obj.blender_obj.data.materials)
        cache[obj_id] = []
        for variant in variants:
            variant_mats = []
            is_default = variant.get("name", "").endswith("_default")
            for mat in base_mats:
                if mat is None:
                    variant_mats.append(None)
                    continue
                if is_default:
                    variant_mats.append(mat)
                    continue
                variant_mats.append(
                    duplicate_material_with_tint(
                        mat,
                        variant["rgb"],
                        roughness=variant.get("roughness"),
                        mix_factor=variant.get("mix_factor", 0.65),
                        variant_name=variant["name"],
                    )
                )
            cache[obj_id].append({"spec": deepcopy(variant), "materials": variant_mats})
    return cache


def assign_materials(obj, materials):
    slots = obj.blender_obj.data.materials
    while len(slots) < len(materials):
        slots.append(None)
    for idx, material in enumerate(materials):
        slots[idx] = material


def randomize_object_appearance(obj, cache):
    obj_id = int(obj.get_cp("category_id"))
    variants = cache.get(obj_id)
    if not variants:
        return None

    default_variant = None
    other_variants = []
    for variant in variants:
        name = variant["spec"].get("name", "")
        if name.endswith("_default"):
            default_variant = variant
        else:
            other_variants.append(variant)

    if default_variant is not None:
        if random.random() < DEFAULT_APPEARANCE_PROB:
            chosen = default_variant
        elif other_variants:
            weights = [float(v["spec"].get("weight", 1.0)) for v in other_variants]
            chosen = random.choices(other_variants, weights=weights, k=1)[0]
        else:
            chosen = default_variant
    else:
        weights = [float(v["spec"].get("weight", 1.0)) for v in variants]
        chosen = random.choices(variants, weights=weights, k=1)[0]

    assign_materials(obj, chosen["materials"])
    return chosen["spec"]["name"]

def create_orange_material():
    mat = bproc.material.create("pose_safe_orange_mat")
    bsdf = mat.get_the_one_node_with_type("BsdfPrincipled")
    mat.set_principled_shader_value("Base Color", [1.0, 0.34, 0.035, 1.0])
    mat.set_principled_shader_value("Roughness", 0.62)
    mat.set_principled_shader_value("Specular IOR Level", 0.45)

    noise = mat.new_node("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 42.0
    noise.inputs["Detail"].default_value = 10.0
    noise.inputs["Roughness"].default_value = 0.62

    color_ramp = mat.new_node("ShaderNodeValToRGB")
    color_ramp.color_ramp.elements[0].position = 0.18
    color_ramp.color_ramp.elements[0].color = [0.88, 0.22, 0.015, 1.0]
    color_ramp.color_ramp.elements[1].position = 1.0
    color_ramp.color_ramp.elements[1].color = [1.0, 0.50, 0.055, 1.0]
    mat.links.new(noise.outputs["Fac"], color_ramp.inputs["Fac"])
    mat.links.new(color_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat



def place_on_floor(obj, location: np.ndarray, frame: int, floor_z: float = 0.0, clearance: float = 0.002) -> None:
    obj.set_location(location.tolist(), frame=frame)
    min_z = float(np.min(obj.get_bound_box(), axis=0)[2])
    if min_z < floor_z + clearance:
        location = location.copy()
        location[2] += floor_z + clearance - min_z
        obj.set_location(location.tolist(), frame=frame)


def triangulate_mesh_for_bop_writer(obj) -> None:
    mesh = obj.blender_obj.data
    if mesh is None or not hasattr(mesh, "polygons"):
        return
    if all(len(face.vertices) == 3 for face in mesh.polygons):
        return

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=list(bm.faces), quad_method="FIXED", ngon_method="BEAUTY")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def keyframe_visibility(obj, visible: bool, frame: int) -> None:
    obj.blender_obj.hide_render = not visible
    obj.blender_obj.hide_viewport = not visible
    obj.blender_obj.keyframe_insert(data_path="hide_render", frame=frame)
    obj.blender_obj.keyframe_insert(data_path="hide_viewport", frame=frame)


def clear_visibility_animation(obj) -> None:
    action = getattr(getattr(obj.blender_obj, "animation_data", None), "action", None)
    if action is None:
        return
    for curve in list(action.fcurves):
        if curve.data_path in {"hide_render", "hide_viewport"}:
            action.fcurves.remove(curve)


def unhide_layer_collection(layer_collection) -> None:
    layer_collection.hide_viewport = False
    for child in layer_collection.children:
        unhide_layer_collection(child)


def force_editable_for_bop_writer(objects: list) -> None:
    bpy.context.scene.frame_set(0)
    if bpy.ops.object.mode_set.poll():
        bpy.ops.object.mode_set(mode="OBJECT")

    for collection in bpy.data.collections:
        collection.hide_viewport = False
    for view_layer in bpy.context.scene.view_layers:
        unhide_layer_collection(view_layer.layer_collection)

    for obj in objects:
        clear_visibility_animation(obj)
        blender_obj = obj.blender_obj
        blender_obj.hide_render = False
        blender_obj.hide_viewport = False
        blender_obj.hide_set(False)

    bpy.context.view_layer.update()


def add_room_surfaces() -> list[tuple[str, list]]:
    surfaces = []
    room_defs = [
        ("bricks", "bricks", "bricks"),
        ("grass", "grass", "grass"),
        ("tiles", "tiles", "tiles"),
        ("lab_blue", "lab_table", "blue_white_wall"),
        ("wood_wall", "wood", "paper"),
        ("concrete_wall", "concrete", "blue_white_wall"),
        ("dark_table", "dark_mat", "concrete"),
        ("paper_table", "paper", "tiles"),
    ]
    for style, floor_style, wall_style in room_defs:
        floor = bproc.object.create_primitive("PLANE", size=2.2, location=[0.0, 0.0, 0.0])
        floor.set_name(f"{style}_floor")
        floor.replace_materials(create_texture_material(f"{style}_floor_mat", floor_style))

        back_wall = bproc.object.create_primitive(
            "PLANE",
            size=2.2,
            location=[0.0, 0.8, 0.55],
            rotation=[math.radians(90), 0.0, 0.0],
        )
        back_wall.set_name(f"{style}_back_wall")
        back_wall.replace_materials(create_texture_material(f"{style}_wall_mat", wall_style))
        surfaces.append((style, [floor, back_wall]))
    return surfaces


def sample_active_objects(ycbv_objs: list, added_objs: list, dense_prob: float) -> set:
    # Keep all added objects visible and sample YCBV clutter around them.
    active = set(added_objs)
    if random.random() < dense_prob:
        num_ycbv = random.randint(18, len(ycbv_objs))
    else:
        num_ycbv = random.randint(12, 18)
    active.update(random.sample(ycbv_objs, num_ycbv))
    return active


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bop-root", default="datasets/BOP_DATASETS")
    parser.add_argument("--ycbv-root", default="datasets/BOP_DATASETS/ycbv")
    parser.add_argument("--orange-model-path", default="datasets/BOP_DATASETS/ycb_custom_centered/models/obj_000017.obj")
    parser.add_argument("--extra-models-dir", default="datasets/BOP_DATASETS/ycbv_extra_objects_textured/models")
    parser.add_argument("--fruit-models-dir", default="datasets/BOP_DATASETS/ycbv_fruit_objects_textured/models")
    parser.add_argument("--force-procedural-orange", action="store_true", help="Replace the textured orange material with a simple procedural orange material.")
    parser.add_argument("--output-dir", default=None, help="BOP root. Defaults to --bop-root. BlenderProc appends <dataset>/train_pbr.")
    parser.add_argument("--dataset-name", default="ycbv_orange_extra_fruit_33_pose_safe")
    parser.add_argument("--orange-obj-id", type=int, default=22)
    parser.add_argument("--num-images", type=int, default=20)
    parser.add_argument("--scene-size", type=int, default=1000)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--spacing", type=float, default=0.145)
    parser.add_argument("--camera-distance-min", type=float, default=1.20)
    parser.add_argument("--camera-distance-max", type=float, default=1.75)
    parser.add_argument("--dense-scene-prob", type=float, default=0.45, help="Probability of rendering most YCBV objects when --random-object-subsets is used.")
    parser.add_argument("--random-object-subsets", action="store_true", help="Use random object subsets. Disabled by default because BlenderProc write_bop annotates all target_objects, including hidden ones.")
    parser.add_argument("--target-obj-prob", type=float, default=0.45, help="Probability of pointing the camera near one of the added objects.")
    parser.add_argument("--gpu-only", action="store_true", help="Use only OPTIX GPU 0 instead of combining GPU and CPU rendering.")
    parser.add_argument("--render-samples", type=int, default=0, help="Override Cycles samples. Zero keeps the BlenderProc default.")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    bproc.init()
    if args.gpu_only:
        bproc.renderer.set_render_devices(
            desired_gpu_device_type="OPTIX",
            desired_gpu_ids=[0],
        )
    if args.render_samples > 0:
        bproc.renderer.set_max_amount_of_samples(args.render_samples)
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
    if args.force_procedural_orange:
        orange.replace_materials(create_orange_material())

    extra_objs = []
    for obj_id, obj_name in EXTRA_OBJECTS.items():
        extra_path = os.path.join(args.extra_models_dir, f"obj_{obj_id:06d}.obj")
        loaded = bproc.loader.load_obj(extra_path)
        if not loaded:
            raise RuntimeError(f"No object loaded from {extra_path}")
        obj = loaded[0]
        obj.set_name(obj_name)
        obj.set_cp("category_id", obj_id)
        extra_objs.append(obj)

    fruit_objs = []
    for obj_id, obj_name in FRUIT_OBJECTS.items():
        fruit_path = os.path.join(args.fruit_models_dir, f"obj_{obj_id:06d}.obj")
        loaded = bproc.loader.load_obj(fruit_path)
        if not loaded:
            raise RuntimeError(f"No object loaded from {fruit_path}")
        obj = loaded[0]
        obj.set_name(obj_name)
        obj.set_cp("category_id", obj_id)
        if obj_id == 27:
            force_opaque_materials(obj)
        fruit_objs.append(obj)

    extra_variant_cache = build_variant_cache(extra_objs, EXTRA_COLOR_VARIANTS)
    fruit_variant_cache = build_variant_cache(fruit_objs, FRUIT_COLOR_VARIANTS)

    target_objects = ycbv_objs + [orange] + extra_objs + fruit_objs
    for obj in target_objects:
        triangulate_mesh_for_bop_writer(obj)

    for obj in target_objects:
        # Do not move the origin here. Moving it makes the rendered object pose
        # inconsistent with the original BOP mesh coordinate frame used later by
        # GT projection, xyz_crop generation, and GDRN training/evaluation.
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

        if args.random_object_subsets:
            active_objects = sample_active_objects(ycbv_objs, [orange] + extra_objs + fruit_objs, dense_prob=args.dense_scene_prob)
            for obj in target_objects:
                keyframe_visibility(obj, obj in active_objects, frame)
        else:
            # Keep all target objects visible. Do not keyframe object visibility
            # here: BlenderProc write_bop later calls mesh_as_trimesh(), and
            # Blender can refuse edit mode if a visibility keyframe leaves the
            # object hidden in the current viewport state.
            active_objects = set(target_objects)
            for obj in target_objects:
                obj.blender_obj.hide_render = False
                obj.blender_obj.hide_viewport = False
                obj.blender_obj.hide_set(False)

        for extra_obj in extra_objs:
            randomize_object_appearance(extra_obj, extra_variant_cache)

        for fruit_obj in fruit_objs:
            randomize_object_appearance(fruit_obj, fruit_variant_cache)

        active_list = list(active_objects)
        active_positions = grid_positions(len(active_list), args.spacing * random.uniform(0.86, 1.15))
        random.shuffle(active_positions)
        random.shuffle(active_list)
        for obj, base_pos in zip(active_list, active_positions):
            jitter = np.random.uniform([-0.05, -0.05, 0.002], [0.05, 0.05, 0.002])
            location = base_pos + jitter
            obj.set_location(location.tolist(), frame=frame)
            obj.set_rotation_euler(
                [
                    random.uniform(-0.28, 0.28),
                    random.uniform(-0.28, 0.28),
                    random.uniform(0.0, 2.0 * math.pi),
                ],
                frame=frame,
            )
            place_on_floor(obj, location, frame=frame)

        if random.random() < args.target_obj_prob:
            focus_obj = random.choice([orange] + extra_objs + fruit_objs)
            focus_loc = np.array(focus_obj.get_location(), dtype=np.float32)
            current_scene_center = focus_loc + np.random.uniform([-0.06, -0.04, 0.02], [0.06, 0.04, 0.12])
        else:
            current_scene_center = scene_center

        azimuth = random.uniform(-0.35 * math.pi, 1.35 * math.pi)
        elevation = random.uniform(math.radians(35.0), math.radians(66.0))
        distance = random.uniform(args.camera_distance_min, args.camera_distance_max)
        camera_location = np.array(
            [
                distance * math.cos(elevation) * math.cos(azimuth),
                distance * math.cos(elevation) * math.sin(azimuth) - 0.15,
                distance * math.sin(elevation),
            ],
            dtype=np.float32,
        )
        bproc.camera.add_camera_pose(look_at(current_scene_center, camera_location), frame=frame)

        light.set_location(np.random.uniform([-0.9, -0.7, 0.8], [0.9, 0.7, 2.3]).tolist(), frame=frame)
        light.set_energy(random.uniform(220.0, 1100.0), frame=frame)

    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    data = bproc.renderer.render()

    # BlenderProc write_bop calls mesh_as_trimesh() on target_objects after
    # rendering. If the current Blender frame or a visibility keyframe leaves
    # an object hidden, Blender refuses to enter edit mode for that object.
    # Clear only visibility animation here; location/rotation keyframes stay
    # untouched so the BOP poses remain the rendered poses.
    force_editable_for_bop_writer(target_objects)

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
