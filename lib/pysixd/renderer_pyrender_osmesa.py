"""CPU-only depth renderer for VSD, built on pyrender + OSMesa.

This mirrors renderer_pyrender.py exactly, except it forces the OSMesa
software backend instead of EGL. It exists so the pose-metric audit scripts
can compute VSD without touching the GPU while a GPU-bound render/training
job owns the device.
"""

import os

os.environ["PYOPENGL_PLATFORM"] = "osmesa"
import numpy as np
import trimesh
import pyrender
from pyrender.constants import RenderFlags

from lib.pysixd import misc, renderer


class Renderer(renderer.Renderer):
    def __init__(self, width, height, mode="depth", bg_color=(0.0, 0.0, 0.0, 0.0)):
        self.mode = mode
        self.bg_color = bg_color
        self.render_rgb = self.mode in ["rgb", "rgb+depth"]
        self.render_depth = self.mode in ["depth", "rgb+depth"]

        self.models = {}
        self.mesh_nodes = {}
        self.model_bbox_corners = {}

        self.height = height
        self.width = width

        self.r = pyrender.OffscreenRenderer(self.width, self.height)
        self.cv_to_gl = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype="float32")

        self.camera = None
        self.cam_node = None
        self.scene = pyrender.Scene(ambient_light=[1.0, 1.0, 1.0], bg_color=bg_color)

    def add_object(self, obj_id, model_path, **kwargs):
        surf_color = kwargs.get("surf_color")
        obj_mesh = trimesh.load(model_path)
        mesh = pyrender.Mesh.from_trimesh(obj_mesh)
        self.models[obj_id] = mesh

        pts = np.array(obj_mesh.vertices)
        bb = misc.calc_3d_bbox(pts[:, 0], pts[:, 1], pts[:, 2])
        self.model_bbox_corners[obj_id] = np.array(
            [
                [bb[0], bb[1], bb[2]],
                [bb[0], bb[1], bb[2] + bb[5]],
                [bb[0], bb[1] + bb[4], bb[2]],
                [bb[0], bb[1] + bb[4], bb[2] + bb[5]],
                [bb[0] + bb[3], bb[1], bb[2]],
                [bb[0] + bb[3], bb[1], bb[2] + bb[5]],
                [bb[0] + bb[3], bb[1] + bb[4], bb[2]],
                [bb[0] + bb[3], bb[1] + bb[4], bb[2] + bb[5]],
            ]
        )

        if surf_color is not None:
            colors = np.tile(list(surf_color) + [1.0], [pts.shape[0], 1])
            mesh = pyrender.Mesh.from_points(obj_mesh.vertices, colors=colors)
            self.models[obj_id] = mesh

    def set_mesh_node_pose(self, obj_id, pose=np.eye(4)):
        if obj_id not in self.mesh_nodes:
            mesh = self.models[obj_id]
            mesh_node = self.scene.add(mesh, pose=pose, parent_node=self.cam_node)
            self.mesh_nodes[obj_id] = mesh_node
        else:
            self.scene.set_pose(self.mesh_nodes[obj_id], pose)

    def remove_object(self, obj_id):
        del self.models[obj_id]
        del self.model_bbox_corners[obj_id]
        if obj_id in self.mesh_nodes:
            self.scene.remove_node(self.mesh_nodes[obj_id])
            del self.mesh_nodes[obj_id]

    def _remove_rendered_objects_except(self, obj_id):
        """Keep each object render isolated, as required by BOP pose errors."""
        for rendered_obj_id, node in list(self.mesh_nodes.items()):
            if rendered_obj_id == obj_id:
                continue
            self.scene.remove_node(node)
            del self.mesh_nodes[rendered_obj_id]

    def set_cam(self, fx, fy, cx, cy, znear=0.01, zfar=10000.0):
        if self.camera is None and self.cam_node is None:
            self.camera = pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy, znear=znear, zfar=zfar)
            self.cam_node = self.scene.add(self.camera, pose=np.eye(4))
        else:
            self.camera.fx = fx
            self.camera.fy = fy
            self.camera.cx = cx
            self.camera.cy = cy
            # Avoid transiently invalid near/far pairs while updating both.
            self.camera.znear = min(1e-4, znear)
            self.camera.zfar = zfar
            self.camera.znear = znear

    def _empty_render(self):
        color = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        depth = np.zeros((self.height, self.width), dtype=np.float32)
        if self.mode == "rgb":
            return {"rgb": color}
        if self.mode == "depth":
            return {"depth": depth}
        return {"rgb": color, "depth": depth}

    def render_object(self, obj_id, R, t, fx, fy, cx, cy, shading="flat"):
        self._remove_rendered_objects_except(obj_id)

        pose_cv = np.eye(4, dtype=np.float32)
        pose_cv[:3, :3], pose_cv[:3, 3] = R, t.squeeze()
        pose_gl = self.cv_to_gl.dot(pose_cv)

        bbox_corners = self.model_bbox_corners[obj_id]
        bbox_corners_ht = np.concatenate((bbox_corners, np.ones((bbox_corners.shape[0], 1))), axis=1).transpose()
        bbox_corners_eye_z = pose_cv[2, :].reshape((1, 4)).dot(bbox_corners_ht)
        clip_near = max(bbox_corners_eye_z.min(), 1e-3)
        clip_far = bbox_corners_eye_z.max()
        if not np.isfinite(clip_far) or clip_far <= clip_near:
            return self._empty_render()

        self.set_cam(fx=fx, fy=fy, cx=cx, cy=cy, znear=clip_near, zfar=clip_far)
        self.set_mesh_node_pose(obj_id, pose_gl)

        ren_flags = RenderFlags.SKIP_CULL_FACES
        if shading == "flat":
            ren_flags = ren_flags | RenderFlags.FLAT
        color, depth = self.r.render(self.scene, flags=ren_flags)
        if self.mode == "rgb":
            return {"rgb": color}
        elif self.mode == "depth":
            return {"depth": depth}
        elif self.mode == "rgb+depth":
            return {"rgb": color, "depth": depth}
