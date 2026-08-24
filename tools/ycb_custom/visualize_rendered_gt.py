"""Visualize BOP/BlenderProc ground-truth annotations on rendered RGB images.

Separated debug views:
- 2D GT bbox from scene_gt_info.json
- projected convex hull of the object mesh using scene_gt.json pose
- RGB object axes projected from the GT pose
"""

import argparse
import json
import os
import os.path as osp

import cv2
import numpy as np

YCBV_ORANGE_NAMES = {
    1: "master_chef_can", 2: "cracker_box", 3: "sugar_box", 4: "tomato_soup_can",
    5: "mustard_bottle", 6: "tuna_fish_can", 7: "pudding_box", 8: "gelatin_box",
    9: "potted_meat_can", 10: "banana", 11: "pitcher_base", 12: "bleach_cleanser",
    13: "bowl", 14: "mug", 15: "power_drill", 16: "wood_block", 17: "scissors",
    18: "large_marker", 19: "large_clamp", 20: "extra_large_clamp", 21: "foam_brick",
    22: "orange", 23: "toothbrush", 24: "toothpaste", 25: "egg_carton", 26: "half_egg_carton",
    27: "apple", 28: "lemon", 29: "strawberry", 30: "pear",
}


def parse_args():
    parser = argparse.ArgumentParser("Visualize rendered BOP GT annotations")
    parser.add_argument("--dataset-root", default="datasets/BOP_DATASETS/ycbv_orange_train_30000/train_pbr")
    parser.add_argument("--scene", default="000000", help="Scene id/folder, e.g. 000000.")
    parser.add_argument("--ycbv-models-dir", default="datasets/BOP_DATASETS/ycbv/models")
    parser.add_argument("--orange-models-dir", default="datasets/BOP_DATASETS/ycbv_orange/models")
    parser.add_argument("--extra-models-dir", default="datasets/BOP_DATASETS/ycbv_extra_objects/models")
    parser.add_argument("--fruit-models-dir", default="datasets/BOP_DATASETS/ycbv_fruit_objects/models")
    parser.add_argument("--ycbv-models-info", default="datasets/BOP_DATASETS/ycbv/models/models_info.json")
    parser.add_argument("--orange-models-info", default="datasets/BOP_DATASETS/ycbv_orange/models/models_info.json")
    parser.add_argument("--extra-models-info", default="datasets/BOP_DATASETS/ycbv_extra_objects/models/models_info.json")
    parser.add_argument("--fruit-models-info", default="datasets/BOP_DATASETS/ycbv_fruit_objects/models/models_info.json")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-images", type=int, default=100, help="Use 0 for all images.")
    parser.add_argument("--start-im-id", type=int, default=0)
    parser.add_argument("--draw-bbox-obj", action="store_true", help="Draw amodal bbox instead of visible bbox.")
    parser.add_argument(
        "--views",
        default="2d,hull,axes",
        help="Comma-separated views to write: 2d,hull,axes,combined.",
    )
    parser.add_argument("--axis-scale", type=float, default=0.35)
    parser.add_argument("--line-thickness", type=int, default=3)
    parser.add_argument("--font-scale", type=float, default=0.45)
    parser.add_argument("--no-labels", action="store_true")
    return parser.parse_args()


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def read_ascii_ply_vertices(path):
    with open(path, "r") as f:
        line = f.readline().strip()
        if line != "ply":
            raise ValueError(f"Not a PLY file: {path}")
        vertex_count = None
        is_ascii = False
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Invalid PLY header: {path}")
            line = line.strip()
            if line == "format ascii 1.0":
                is_ascii = True
            elif line.startswith("element vertex"):
                vertex_count = int(line.split()[-1])
            elif line == "end_header":
                break
        if not is_ascii:
            raise ValueError(f"Only ASCII PLY is supported here: {path}")
        if vertex_count is None:
            raise ValueError(f"PLY vertex count not found: {path}")
        pts = []
        for _ in range(vertex_count):
            vals = f.readline().strip().split()
            if len(vals) < 3:
                continue
            pts.append([float(vals[0]), float(vals[1]), float(vals[2])])
    pts = np.asarray(pts, dtype=np.float32)
    # BOP poses in scene_gt are in millimetres. YCBV meshes are already mm, the custom orange mesh is metres.
    if pts.size > 0 and float(np.max(np.abs(pts))) < 10.0:
        pts = pts * 1000.0
    return pts


def model_path_for_obj(obj_id, ycbv_models_dir, orange_models_dir, extra_models_dir, fruit_models_dir):
    obj_id = int(obj_id)
    if obj_id == 22:
        return osp.join(orange_models_dir, "obj_000022.ply")
    if 23 <= obj_id <= 26:
        return osp.join(extra_models_dir, f"obj_{obj_id:06d}.ply")
    if obj_id >= 27:
        return osp.join(fruit_models_dir, f"obj_{obj_id:06d}.ply")
    return osp.join(ycbv_models_dir, f"obj_{obj_id:06d}.ply")


def load_vertices_cache(obj_ids, ycbv_models_dir, orange_models_dir, extra_models_dir, fruit_models_dir):
    cache = {}
    for obj_id in sorted(set(int(x) for x in obj_ids)):
        path = model_path_for_obj(obj_id, ycbv_models_dir, orange_models_dir, extra_models_dir, fruit_models_dir)
        if not osp.exists(path):
            print(f"Missing model for obj_id={obj_id}: {path}")
            continue
        cache[obj_id] = read_ascii_ply_vertices(path)
    return cache


def project_points(points_mm, K, R, t_mm):
    pts_cam = (R @ points_mm.T).T + t_mm.reshape(1, 3)
    valid = pts_cam[:, 2] > 1e-6
    pts_cam = pts_cam[valid]
    if pts_cam.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)
    pts_h = (K @ pts_cam.T).T
    return (pts_h[:, :2] / pts_h[:, 2:3]).astype(np.float32)


def draw_2d_bbox(img, bbox_xywh, color, thickness, label=None, font_scale=0.45):
    x, y, w, h = [int(round(v)) for v in bbox_xywh]
    cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness, cv2.LINE_AA)
    if label:
        cv2.putText(img, label, (x, max(16, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)


def draw_convex_hull(img, pts2d, color, thickness):
    if pts2d.shape[0] < 3:
        return
    hull = cv2.convexHull(np.round(pts2d).astype(np.int32))
    cv2.drawContours(img, [hull], -1, color, thickness, cv2.LINE_AA)


def draw_axes(img, K, R, t_mm, axis_len_mm, thickness):
    axes = np.array(
        [[0.0, 0.0, 0.0], [axis_len_mm, 0.0, 0.0], [0.0, axis_len_mm, 0.0], [0.0, 0.0, axis_len_mm]],
        dtype=np.float32,
    )
    pts = project_points(axes, K, R, t_mm)
    if pts.shape[0] != 4:
        return
    pts = np.round(pts).astype(np.int32)
    origin = tuple(pts[0])
    cv2.line(img, origin, tuple(pts[1]), (0, 0, 255), thickness + 1, cv2.LINE_AA)
    cv2.line(img, origin, tuple(pts[2]), (0, 255, 0), thickness + 1, cv2.LINE_AA)
    cv2.line(img, origin, tuple(pts[3]), (255, 0, 0), thickness + 1, cv2.LINE_AA)


def write_legend(out_dir, view):
    legend = np.full((70, 640, 3), 255, dtype=np.uint8)
    if view == "2d":
        lines = ["2D GT bboxes from scene_gt_info.json", "green: YCBV objects | orange: orange"]
    elif view == "hull":
        lines = ["Projected convex hull of GT mesh pose", "blue: YCBV objects | orange: orange"]
    elif view == "axes":
        lines = ["GT object axes", "X red | Y green | Z blue"]
    else:
        lines = ["Combined GT overlay", "2D bbox + convex hull + axes"]
    for i, text in enumerate(lines):
        cv2.putText(legend, text, (12, 25 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.imwrite(osp.join(out_dir, "legend.png"), legend)


def main():
    args = parse_args()
    scene_id = int(args.scene)
    scene_name = f"{scene_id:06d}"
    scene_dir = osp.join(args.dataset_root, scene_name)
    if not osp.isdir(scene_dir):
        raise FileNotFoundError(f"Scene folder not found: {scene_dir}")

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    valid_views = {"2d", "hull", "axes", "combined"}
    unknown = [v for v in views if v not in valid_views]
    if unknown:
        raise ValueError(f"Unknown views: {unknown}. Valid: {sorted(valid_views)}")

    base_out_dir = args.output_dir or osp.join("output", f"debug_render_gt_scene_{scene_name}_separated")
    os.makedirs(base_out_dir, exist_ok=True)
    view_dirs = {view: osp.join(base_out_dir, view) for view in views}
    for view, out_dir in view_dirs.items():
        os.makedirs(out_dir, exist_ok=True)
        write_legend(out_dir, view)

    gt = load_json(osp.join(scene_dir, "scene_gt.json"))
    gt_info = load_json(osp.join(scene_dir, "scene_gt_info.json"))
    scene_camera = load_json(osp.join(scene_dir, "scene_camera.json"))
    models_info = load_json(args.ycbv_models_info)
    if osp.exists(args.orange_models_info):
        models_info.update(load_json(args.orange_models_info))
    if osp.exists(args.extra_models_info):
        models_info.update(load_json(args.extra_models_info))
    if osp.exists(args.fruit_models_info):
        models_info.update(load_json(args.fruit_models_info))

    obj_ids = []
    for annos in gt.values():
        obj_ids.extend(int(anno["obj_id"]) for anno in annos)
    vertices_cache = load_vertices_cache(
        obj_ids,
        args.ycbv_models_dir,
        args.orange_models_dir,
        args.extra_models_dir,
        args.fruit_models_dir,
    )

    image_ids = sorted(int(k) for k in gt.keys() if int(k) >= int(args.start_im_id))
    if args.max_images > 0:
        image_ids = image_ids[: args.max_images]

    written = {view: 0 for view in views}
    for im_id in image_ids:
        key = str(im_id)
        rgb_path = osp.join(scene_dir, "rgb", f"{im_id:06d}.jpg")
        if not osp.exists(rgb_path):
            rgb_path = osp.join(scene_dir, "rgb", f"{im_id:06d}.png")
        img = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"Skipping missing image: {rgb_path}")
            continue

        K = np.array(scene_camera[key]["cam_K"], dtype=np.float32).reshape(3, 3)
        annos = gt[key]
        infos = gt_info[key]
        canvases = {view: img.copy() for view in views}

        for inst_id, anno in enumerate(annos):
            obj_id = int(anno["obj_id"])
            info = models_info.get(str(obj_id))
            vertices = vertices_cache.get(obj_id)
            if info is None or vertices is None:
                continue

            R = np.array(anno["cam_R_m2c"], dtype=np.float32).reshape(3, 3)
            t_mm = np.array(anno["cam_t_m2c"], dtype=np.float32).reshape(3)
            bbox_key = "bbox_obj" if args.draw_bbox_obj else "bbox_visib"
            bbox2d = infos[inst_id].get(bbox_key, infos[inst_id].get("bbox_obj"))
            if bbox2d is None or bbox2d[2] <= 0 or bbox2d[3] <= 0:
                continue

            is_special = obj_id >= 22
            bbox_color = (0, 140, 255) if is_special else (0, 255, 0)
            hull_color = (0, 140, 255) if is_special else (255, 0, 0)
            label = None if args.no_labels else f"{obj_id}:{YCBV_ORANGE_NAMES.get(obj_id, 'obj')}"

            if "2d" in canvases:
                draw_2d_bbox(canvases["2d"], bbox2d, bbox_color, args.line_thickness, label, args.font_scale)
            if "combined" in canvases:
                draw_2d_bbox(canvases["combined"], bbox2d, bbox_color, args.line_thickness, label, args.font_scale)

            pts2d = project_points(vertices, K, R, t_mm)
            if "hull" in canvases:
                draw_convex_hull(canvases["hull"], pts2d, hull_color, args.line_thickness)
            if "combined" in canvases:
                draw_convex_hull(canvases["combined"], pts2d, hull_color, args.line_thickness)

            axis_len = float(info.get("diameter", 100.0)) * float(args.axis_scale)
            if "axes" in canvases:
                draw_axes(canvases["axes"], K, R, t_mm, axis_len, args.line_thickness)
            if "combined" in canvases:
                draw_axes(canvases["combined"], K, R, t_mm, axis_len, args.line_thickness)

        for view, canvas in canvases.items():
            out_path = osp.join(view_dirs[view], f"scene_{scene_name}_im_{im_id:06d}_{view}.jpg")
            cv2.imwrite(out_path, canvas)
            written[view] += 1

    print(f"Scene: {scene_dir}")
    print(f"Output base: {base_out_dir}")
    for view in views:
        print(f"  {view}: {view_dirs[view]} ({written[view]} images)")


if __name__ == "__main__":
    main()
