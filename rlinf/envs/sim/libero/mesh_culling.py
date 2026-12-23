# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Conservative mesh culling for LIBERO's fixed perspective RGB cameras."""

from collections.abc import Iterator
from contextlib import contextmanager

import mujoco as mj
import numpy as np


def _mesh_bounds(model):
    """Return the center and half-extents of each mesh in local coordinates."""
    boxes = np.empty((model.nmesh, 6), dtype=np.float64)
    for i, (start, count) in enumerate(
        zip(model.mesh_vertadr, model.mesh_vertnum, strict=True)
    ):
        verts = model.mesh_vert[start : start + count].astype(np.float64)
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        boxes[i, :3] = (lo + hi) * 0.5
        boxes[i, 3:] = (hi - lo) * 0.5
    return boxes


def _planes(cam, aspect):
    """Return inward facing unit normals and eye-relative offsets."""
    z = cam.forward.astype(np.float64)
    z /= np.linalg.norm(z)
    x = np.cross(z, cam.up)
    x /= np.linalg.norm(x)
    y = np.cross(x, z)
    near = cam.frustum_near
    half = cam.frustum_width or 0.5 * aspect * (cam.frustum_top - cam.frustum_bottom)
    left, right = cam.frustum_center - half, cam.frustum_center + half
    planes = np.stack(
        (
            near * x - left * z,
            right * z - near * x,
            near * y - cam.frustum_bottom * z,
            cam.frustum_top * z - near * y,
            z,
            -z,
        )
    )
    planes /= np.linalg.norm(planes, axis=1, keepdims=True)
    return planes, np.array([0.0, 0.0, 0.0, 0.0, -near, cam.frustum_far])


def _outside(geom, box, eye, planes, offsets):
    rotation = geom.mat.reshape(3, 3)
    center = rotation @ box[:3] + geom.pos - eye
    # Keep an extra 3 mm around the frustum to avoid borderline float32 clips.
    radius = np.abs(planes @ rotation) @ box[3:]
    return np.any(planes @ center + offsets + radius < -0.003)


def _visible_pass(scene):
    if (
        scene.stereo
        or scene.enabletransform
        or any(c.orthographic for c in scene.camera)
    ):
        return False
    # An off-camera mesh can still cast a shadow or appear in a reflection.
    if scene.flags[mj.mjtRndFlag.mjRND_SHADOW] and any(
        light.castshadow for light in scene.lights[: scene.nlight]
    ):
        return False
    return not (
        scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]
        and any(
            g.reflectance > 0 and g.type == mj.mjtGeom.mjGEOM_PLANE
            for g in scene.geoms[: scene.ngeom]
        )
    )


def _reflections(scene, eye):
    """Keep the rays through each reflective box's top face as well."""
    views = []
    if not scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]:
        return views
    for g in scene.geoms[: scene.ngeom]:
        if g.reflectance <= 0 or g.type != mj.mjtGeom.mjGEOM_BOX:
            continue
        x, y, normal = g.mat.astype(np.float64).reshape(3, 3).T
        face = g.pos + g.size[2] * normal
        height = (eye - face) @ normal
        if height <= 0.01 or g.dataid >= 0:
            return None
        # A ray seen in the reflection must pass from the virtual eye
        # through the top rectangle. Expand its edges by 15 mm.
        virtual = eye - 2 * height * normal
        delta = face - virtual
        sides = []
        for axis, half in ((x, g.size[0]), (y, g.size[1])):
            center = delta @ axis
            sides.extend(
                (
                    height * axis - (center - half - 0.015) * normal,
                    (center + half + 0.015) * normal - height * axis,
                )
            )
        planes = np.stack(sides)
        planes /= np.linalg.norm(planes, axis=1, keepdims=True)
        views.append((virtual, planes, np.zeros(4)))
    return views


class MeshCuller:
    """Cull only complete meshes outside a fixed camera's mono viewing volume."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.model = ctx.model._model
        self.boxes = _mesh_bounds(self.model)
        self.validated = {}
        self.static_mesh = None
        self.main_camera = None
        self.original = ctx.render
        self.stats = [0] * 6
        self.face_stats = [0, 0]

    @contextmanager
    def capture(self) -> Iterator[list[int]]:
        """Limit changes to the current worker's last action in one chunk."""
        self.stats = [0] * 6
        self.face_stats = [0, 0]
        self.ctx.render = self._render
        try:
            yield self.stats
        finally:
            del self.ctx.render

    def _render(self, width, height, camera_id=None, segmentation=False):
        ctx = self.ctx
        key = (camera_id, width, height)
        self.stats[0] += 1
        if (
            segmentation
            or camera_id is None
            or camera_id < 0
            or width > ctx.con.offWidth
            or height > ctx.con.offHeight
            or self.validated.get(key) is False
        ):
            return self.original(width, height, camera_id, segmentation)

        ctx.cam.type = mj.mjtCamera.mjCAMERA_FIXED
        ctx.cam.fixedcamid = camera_id
        scene = ctx.scn
        mj.mjv_updateScene(
            self.model,
            ctx.data._data,
            ctx.vopt,
            ctx.pert,
            ctx.cam,
            mj.mjtCatBit.mjCAT_ALL,
            scene,
        )
        rect = mj.MjrRect(0, 0, width, height)
        if not _visible_pass(scene):
            return mj.mjr_render(rect, scene, ctx.con)

        cam = mj.mjv_averageCamera(*scene.camera)
        planes, offsets = _planes(cam, width / height)
        reflected = _reflections(scene, cam.pos)
        if reflected is None:
            return mj.mjr_render(rect, scene, ctx.con)
        removed = []
        try:
            for geom in scene.geoms[: scene.ngeom]:
                if (
                    geom.type != mj.mjtGeom.mjGEOM_MESH
                    or geom.objtype != mj.mjtObj.mjOBJ_GEOM
                    or geom.objid < 0
                ):
                    continue
                mesh = int(self.model.geom_dataid[geom.objid])
                # MuJoCo reserves the odd display list for the convex hull.
                if mesh < 0 or geom.dataid != 2 * mesh:
                    continue
                if _outside(geom, self.boxes[mesh], cam.pos, planes, offsets) and all(
                    _outside(geom, self.boxes[mesh], *view) for view in reflected
                ):
                    removed.append((geom, geom.dataid))
                    geom.dataid = -1
            if self.static_mesh is not None and camera_id == self.main_camera:
                saved = self.static_mesh.draw(
                    ctx, rect, [(cam.pos, planes, offsets), *reflected]
                )
                self.face_stats = [int(saved > 0), saved]
            else:
                mj.mjr_render(rect, scene, ctx.con)
        finally:
            for geom, original_id in removed:
                geom.dataid = original_id
        if not removed and not self.face_stats[0]:
            return
        self.stats[1] += 1
        self.stats[2] += len(removed)
        self.stats[3] += sum(int(self.model.mesh_facenum[d // 2]) for _, d in removed)
        if key not in self.validated:
            # Leave the reference in the framebuffer for the caller to read.
            pixels = ctx.read_pixels(width, height)
            self.original(width, height, camera_id, segmentation)
            self.validated[key] = np.array_equal(pixels, ctx.read_pixels(width, height))
            self.stats[4] += 1
            self.stats[5] += int(not self.validated[key])
