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


"""Private OSMesa display lists for a fixed LIBERO RGB camera."""

import copy
import logging

import mujoco as mj
import numpy as np

# Soft resets move the tabletop within the same plane. Its reflected eye is
# unchanged, but the normals of the four bounding planes can rotate.
_MIRROR_DRIFT = 0.045


def _covered_planes(initial, current):
    """Return whether all mirror normals remain in the original envelope."""
    return len(initial) == len(current) and all(
        a.shape == b.shape and np.all(np.linalg.norm(a - b, axis=1) <= _MIRROR_DRIFT)
        for a, b in zip(initial, current, strict=True)
    )


def _visible_faces(vertices, faces, views):
    """Conservatively keep triangles seen directly or via any supported mirror."""
    keep = np.zeros(len(faces), dtype=bool)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    limit = -0.02 * np.linalg.norm(normal, axis=1)
    for i, (eye, planes, offsets) in enumerate(views):
        # Require all three vertices beyond the same plane. Keep 10 mm
        # extra for direct views, 40 mm for reflected cones, and grazing faces.
        distance = (vertices - eye) @ planes.T + offsets
        if i:
            # For a fixed reflected eye, the signed distance can increase by
            # at most ||vertex - eye|| * ||new_normal - original_normal||.
            # Grow the cone before dropping any triangles. Never relax the
            # backface check or compare successive frames incrementally.
            distance += _MIRROR_DRIFT * np.linalg.norm(
                vertices - eye, axis=1, keepdims=True
            )
        visible = (distance[faces].max(axis=1) >= (-0.04 if i else -0.01)).all(axis=1)
        visible &= np.sum((eye - a) * normal, axis=1) >= limit
        keep |= visible
    return keep


def _candidates(model, scene):
    """Use only single-instance, opaque, static world meshes."""
    flags = scene.flags
    if not flags[mj.mjtRndFlag.mjRND_CULL_FACE] or any(
        flags[f]
        for f in (
            mj.mjtRndFlag.mjRND_WIREFRAME,
            mj.mjtRndFlag.mjRND_SEGMENT,
            mj.mjtRndFlag.mjRND_IDCOLOR,
        )
    ):
        return {}
    single = {}
    for geom in scene.geoms[: scene.ngeom]:
        if geom.type != mj.mjtGeom.mjGEOM_MESH or geom.dataid < 0:
            continue
        mid = geom.dataid // 2
        if mid >= model.nmesh or model.mesh_facenum[mid] < 4000:
            continue
        if (
            mid in single
            or geom.objtype != mj.mjtObj.mjOBJ_GEOM
            or geom.objid < 0
            or geom.dataid != 2 * mid
            or model.geom_dataid[geom.objid] != mid
            or model.body_weldid[model.geom_bodyid[geom.objid]] != 0
            or geom.rgba[3] < 1
        ):
            single[mid] = None
        else:
            single[mid] = geom
    return {k: v for k, v in single.items() if v is not None}


def _upload(model, con, meshes, views):
    # MuJoCo copies all MjModel buffers. Never edit the simulator's model,
    # which is shared with the wrist renderer and the physics engine.
    private = copy.copy(model)
    attrs = ("mesh_face", "mesh_facenormal", "mesh_facetexcoord")
    if any(
        np.shares_memory(getattr(private, k), getattr(model, k))
        for k in (*attrs, "mesh_facenum")
    ):
        raise RuntimeError("Expected an independent MuJoCo model")
    saved = 0
    for mid, geom in meshes.items():
        v = model.mesh_vertadr[mid]
        local = model.mesh_vert[v : v + model.mesh_vertnum[mid]]
        world = local @ geom.mat.astype(np.float64).reshape(3, 3).T + geom.pos
        start, n = model.mesh_faceadr[mid], model.mesh_facenum[mid]
        src = slice(start, start + n)
        keep = _visible_faces(world, model.mesh_face[src], views)
        if not keep.any():
            keep[0] = True
        count = int(keep.sum())
        if count == n:
            continue
        dst = slice(start, start + count)
        for key in attrs:
            getattr(private, key)[dst] = getattr(model, key)[src][keep]
        private.mesh_facenum[mid] = count
        mj.mjr_uploadMesh(private, con, mid)
        saved += int(n) - count
    return saved


class StaticMeshBank:
    """Compile once per main context and restore the original bank after each draw."""

    def __init__(self):
        self.key = None
        self.mirror_planes = ()
        self.base = 0
        self.size = 0
        self.saved = 0
        self.disabled = False

    def _build(self, ctx, meshes, views):
        from OpenGL import GL

        con = ctx.con
        original = con.baseMesh
        self.size = con.rangeMesh
        self.base = GL.glGenLists(self.size)
        if not self.base:
            raise RuntimeError("No private GL display lists available")
        try:
            # Forward all untouched meshes, including convex hulls.
            for i in range(self.size):
                GL.glNewList(self.base + i, GL.GL_COMPILE)
                try:
                    GL.glCallList(original + i)
                finally:
                    GL.glEndList()
            con.baseMesh = self.base
            self.saved = _upload(ctx.model._model, con, meshes, views)
        finally:
            con.baseMesh = original

    def draw(self, ctx, rect, views):
        con = ctx.con
        original = con.baseMesh
        if not self.disabled:
            model = ctx.model._model
            meshes = _candidates(model, ctx.scn)
            key = (
                original,
                con.rangeMesh,
                ctx.scn.flags.tobytes(),
                tuple(v.tobytes() for v in views[0]),
                tuple(
                    (eye.tobytes(), offset.tobytes()) for eye, _, offset in views[1:]
                ),
                tuple(
                    (mid, g.objid, g.pos.tobytes(), g.mat.tobytes())
                    for mid, g in meshes.items()
                ),
            )
            mirror_planes = tuple(p for _, p, _ in views[1:])
            if self.key is None:
                self.mirror_planes = tuple(p.copy() for p in mirror_planes)
                self.key = key
                if (
                    con.rangeMesh != 2 * model.nmesh
                    or sum(int(model.mesh_facenum[i]) for i in meshes) < 50000
                ):
                    self.disabled = True
                else:
                    try:
                        self._build(ctx, meshes, views)
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Using original OSMesa meshes"
                        )
                        self.release(ctx)
            if (
                self.base
                and key == self.key
                and _covered_planes(self.mirror_planes, mirror_planes)
            ):
                try:
                    con.baseMesh = self.base
                    mj.mjr_render(rect, ctx.scn, con)
                finally:
                    con.baseMesh = original
                return self.saved
        mj.mjr_render(rect, ctx.scn, con)
        return 0

    def release(self, ctx):
        self.disabled = True
        if self.base:
            from OpenGL import GL

            ctx.gl_ctx.make_current()
            GL.glDeleteLists(self.base, self.size)
            self.base = 0
