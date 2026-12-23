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


"""Render the LIBERO-10 wrist view alongside the fixed camera on OSMesa."""

import copy
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from rlinf.envs.sim.libero.mesh_culling import MeshCuller

logger = logging.getLogger(__name__)


class _WristContext:
    """Own the GL resources on a single thread. Only the model is shared."""

    def __init__(self, ctx):
        self.gl = mj.GLContext(ctx.con.offWidth, ctx.con.offHeight)
        self.gl.make_current()
        self.model = ctx.model
        self.con = mj.MjrContext(ctx.model._model, mj.mjtFontScale.mjFONTSCALE_150)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.scn = mj.MjvScene(ctx.model._model, maxgeom=ctx.scn.maxgeom)
        self.cam = mj.MjvCamera()
        self.culler = MeshCuller(self)

    def render(self, *args):
        from robosuite.utils.binding_utils import MjRenderContext

        return MjRenderContext.render(self, *args)

    def read_pixels(self, *args):
        from robosuite.utils.binding_utils import MjRenderContext

        return MjRenderContext.read_pixels(self, *args)

    def draw(self, width, height, camera, data, options, perturb, flags):
        self.data = SimpleNamespace(_data=data)
        self.vopt, self.pert = options, perturb
        self.scn.flags[:] = flags
        with self.culler.capture() as counters:
            self.render(width, height, camera)
            return self.read_pixels(width, height), counters

    def close(self):
        self.con.free()
        self.gl.free()


class CameraPair:
    """Speculatively render the second RGB sensor for the same physics sample."""

    def __init__(self, ctx, *, static_mesh_faces=False):
        self.ctx = ctx
        self.main = MeshCuller(ctx)
        if static_mesh_faces:
            from rlinf.envs.sim.libero.static_mesh import StaticMeshBank

            self.main.static_mesh = StaticMeshBank()
            self.main.main_camera = ctx.model.camera_name2id("agentview")
        self.worker = None
        self.pool = None
        self.checked = set()
        self.wrist = ctx.model.camera_name2id("robot0_eye_in_hand")
        self.pending = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wrist")
        try:
            self.worker = self.pool.submit(_WristContext, ctx).result()
        except Exception:
            logger.exception(
                "Independent OSMesa context unavailable, using serial cameras"
            )
            self.close()

    def close(self):
        if getattr(self.main, "static_mesh", None) is not None:
            self.main.static_mesh.release(self.ctx)
        if self.pool is not None:
            try:
                if self.worker is not None:
                    self.pool.submit(self.worker.close).result()
            finally:
                self.pool.shutdown(wait=True)
                self.pool = None
                self.worker = None

    @contextmanager
    def capture(self):
        # A capture covers exactly one final action. Never reuse a frame in
        # another observation, even if an exception interrupts sensor updates.
        sim = self.ctx.sim
        result = [0] * 9
        self.counts = result
        with self.main.capture() as counts:
            if self.worker is None or "render" in vars(sim):
                yield result
                result[:6] = counts
                return
            self.original = sim.render
            sim.render = self._render
            try:
                yield result
            finally:
                del sim.render
                if self.pending is not None:
                    self.pending[1].result()
                    self.pending = None
                result[:6] = [a + b for a, b in zip(counts, result[:6], strict=True)]

    def _render(
        self,
        width=None,
        height=None,
        *,
        camera_name=None,
        depth=False,
        mode="offscreen",
        device_id=-1,
        segmentation=False,
    ):
        opts = {
            "width": width,
            "height": height,
            "camera_name": camera_name,
            "depth": depth,
            "mode": mode,
            "device_id": device_id,
            "segmentation": segmentation,
        }
        if (
            self.worker is None
            or depth
            or segmentation
            or mode != "offscreen"
            or (width, height) != (256, 256)
        ):
            return self.original(**opts)
        c = self.ctx
        key = (width, height, c.data._data.time)
        if camera_name == "agentview" and self.pending is None:
            # mjv_updateScene uses mutable MjData scratch space. Snapshot it
            # before starting either view and keep both GL contexts private.
            self.pending = (
                key,
                self.pool.submit(
                    self.worker.draw,
                    width,
                    height,
                    self.wrist,
                    copy.copy(c.data._data),
                    copy.copy(c.vopt),
                    copy.copy(c.pert),
                    c.scn.flags.copy(),
                ),
            )
        if (
            camera_name != "robot0_eye_in_hand"
            or self.pending is None
            or key != self.pending[0]
        ):
            return self.original(**opts)
        _, future = self.pending
        self.pending = None
        try:
            image, aux = future.result()
        except Exception:
            logger.exception("Parallel wrist render failed, using serial cameras")
            self.close()
            return self.original(**opts)
        self.counts[6] += 1
        if (width, height) not in self.checked:
            # Validate the very first pair against the serial wrist path.
            # Exclude this extra draw from the normal culling counters.
            before = self.main.stats.copy()
            reference = self.original(**opts)
            self.main.stats[:] = before
            self.counts[7] += 1
            if not np.array_equal(image, reference):
                self.counts[8] += 1
                self.close()
                return reference
            self.checked.add((width, height))
            image = reference
        self.counts[:6] = [a + b for a, b in zip(self.counts[:6], aux, strict=True)]
        return image
