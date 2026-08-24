#!/usr/bin/env python3
import blenderproc as bproc

"""Render the custom orange as BOP train_pbr data with BlenderProc."""

import argparse
import math
import os
import random

import numpy as np


YCBV_K = np.array(
    [
        [1066.778, 0.0, 312.9869],
        [0.0, 1067.487, 241.3109],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


def sample_camera_pose(distance_min: float, distance_max: float) -> np.ndarray:
    radius = random.uniform(distance_min, distance_max)
    azimuth = random.uniform(0.0, 2.0 * math.pi)
    elevation = random.uniform(math.radians(-35.0), math.radians(55.0))
    location = np.array(
        [
            radius * math.cos(elevation) * math.cos(azimuth),
            radius * math.cos(elevation) * math.sin(azimuth),
            radius * math.sin(elevation),
        ]
    )
    poi = np.random.normal(0.0, 0.01, 3)
    rotation = bproc.camera.rotation_from_forward_vec(
        poi - location,
        inplane_rot=random.uniform(-math.pi, math.pi),
    )
    return bproc.math.build_transformation_mat(location, rotation)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bop-root", default="datasets/BOP_DATASETS")
    parser.add_argument("--model-path", default="datasets/BOP_DATASETS/ycb_custom/models/obj_000017.obj")
    parser.add_argument("--output-dir", default=None, help="BOP root. Defaults to --bop-root. BlenderProc appends <dataset>/train_pbr.")
    parser.add_argument("--dataset-name", default="ycb_custom")
    parser.add_argument("--obj-id", type=int, default=17)
    parser.add_argument("--num-images", type=int, default=1000)
    parser.add_argument("--scene-size", type=int, default=1000)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--distance-min", type=float, default=0.35)
    parser.add_argument("--distance-max", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    bproc.init()
    bproc.camera.set_resolution(args.width, args.height)
    bproc.camera.set_intrinsics_from_K_matrix(YCBV_K, args.width, args.height)

    objs = bproc.loader.load_obj(args.model_path)
    if not objs:
        raise RuntimeError(f"No objects loaded from {args.model_path}")
    target = objs[0]
    target.set_name("017_orange")
    target.set_cp("category_id", args.obj_id)
    target.set_cp("bop_dataset_name", args.dataset_name)
    target.set_cp("model_path", os.path.abspath(args.model_path))

    target.set_location([0.0, 0.0, 0.0])
    target.set_rotation_euler(
        [
            random.uniform(0.0, 2.0 * math.pi),
            random.uniform(0.0, 2.0 * math.pi),
            random.uniform(0.0, 2.0 * math.pi),
        ]
    )

    light = bproc.types.Light()
    light.set_type("POINT")

    for frame in range(args.num_images):
        target.set_rotation_euler(
            [
                random.uniform(0.0, 2.0 * math.pi),
                random.uniform(0.0, 2.0 * math.pi),
                random.uniform(0.0, 2.0 * math.pi),
            ],
            frame=frame,
        )
        light.set_location(np.random.uniform([-1.5, -1.5, 0.2], [1.5, 1.5, 2.0]).tolist(), frame=frame)
        light.set_energy(random.uniform(150.0, 900.0), frame=frame)
        bproc.camera.add_camera_pose(sample_camera_pose(args.distance_min, args.distance_max), frame=frame)

    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    data = bproc.renderer.render()
    bproc.writer.write_bop(
        args.output_dir or args.bop_root,
        target_objects=[target],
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
