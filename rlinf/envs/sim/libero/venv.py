# Copyright 2025 The RLinf Authors.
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

import copy
import multiprocessing
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from multiprocessing import connection
from typing import Any, Callable, Optional, Union

import gym
import numpy as np

from rlinf.envs.sim.libero.art_state import object_state
from rlinf.envs.sim.libero.utils import import_libero_module
from rlinf.envs.venv import (
    BaseVectorEnv,
    CloudpickleWrapper,
    EnvWorker,
    ShArray,
    SubprocEnvWorker,
    SubprocVectorEnv,
    _setup_buf,
)

gym_old_venv_step_type = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
gym_new_venv_step_type = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]
warnings.simplefilter("once", DeprecationWarning)

LIBERO_CAMERA_OBS_NAMES = ("agentview_image", "robot0_eye_in_hand_image")


def _update_subgoal_progress(env) -> dict[str, float | int | bool]:
    """Advance the ordered goals once per control step."""
    core = env.env
    core._check_success(inc=True)
    completed = len(core._satisfied_subgoals)
    total = core.get_goal_sequence_len()
    return {
        "strict_success": completed >= total and bool(core._check_success()),
        "subgoals_completed": completed,
        "subgoals_total": total,
        "subgoal_progress": completed / total,
        "overshot": bool(core._overshot),
    }


def _set_camera_rendering(env, enabled: bool) -> None:
    """Enable or disable LIBERO camera observables without resetting the env."""
    rob = getattr(env, "env", env)
    while hasattr(rob, "env"):
        rob = rob.env
    observables = getattr(rob, "_observables", None)
    if observables is None:
        return
    for name in LIBERO_CAMERA_OBS_NAMES:
        if name in observables:
            observables[name]._enabled = enabled


@contextmanager
def _split_osc_step(env) -> Iterator[bool]:
    """Use a single position and velocity pass before each OSC control update."""
    import mujoco

    sim = env.sim
    model, data = sim.model._model, sim.data._data
    robots = env.env.robots
    # OSC reads position, velocity, Jacobians and inertia before applying
    # torque. Other controllers or callbacks may need acceleration as well.
    if (
        model.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER
        or len(robots) != 1
        or robots[0].controller.name != "OSC_POSE"
        or robots[0].controller.sim is not sim
        or mujoco.get_mjcb_control() is not None
        or mujoco.get_mjcb_sensor() is not None
        or mujoco.get_mjcb_passive() is not None
        or "forward" in vars(sim)
        or "step" in vars(sim)
    ):
        yield False
        return

    prepared = False

    def prepare() -> None:
        nonlocal prepared
        # RobotEnv and its OSC controller both call forward before step.
        if not prepared:
            mujoco.mj_step1(model, data)
            prepared = True

    def integrate() -> None:
        nonlocal prepared
        if not prepared:
            raise RuntimeError("Expected a MuJoCo forward pass before integration.")
        mujoco.mj_step2(model, data)
        prepared = False

    # Scope both overrides to this process, simulator and action chunk.
    # Resets and state restores still run full forward dynamics.
    sim.forward, sim.step = prepare, integrate
    try:
        yield True
        if prepared:
            raise RuntimeError("Incomplete MuJoCo control step at chunk boundary.")
    finally:
        del sim.forward, sim.step


def _worker(
    parent: connection.Connection,
    p: connection.Connection,
    env_fn_wrapper: CloudpickleWrapper,
    obs_bufs: Optional[Union[dict, tuple, ShArray]] = None,
    is_libero_mem: bool = False,
    parallel_cameras: bool = False,
    static_mesh_faces: bool = False,
    resize_policy_images: bool = False,
) -> None:
    def _encode_obs(
        obs: Union[dict, tuple, np.ndarray], buffer: Union[dict, tuple, ShArray]
    ) -> None:
        if isinstance(obs, np.ndarray) and isinstance(buffer, ShArray):
            buffer.save(obs)
        elif isinstance(obs, tuple) and isinstance(buffer, tuple):
            for o, b in zip(obs, buffer):
                _encode_obs(o, b)
        elif isinstance(obs, dict) and isinstance(buffer, dict):
            for k in obs.keys():
                _encode_obs(obs[k], buffer[k])
        return None

    parent.close()
    env = env_fn_wrapper.data()
    verify_resize = True

    def make_pair():
        if not parallel_cameras:
            return None
        from rlinf.envs.sim.libero.camera_pair import CameraPair

        return CameraPair(
            env.sim._render_context_offscreen, static_mesh_faces=static_mesh_faces
        )

    def close_pair():
        if parallel_cameras and culler is not None:
            culler.close()

    # Build the worker's context during simulator initialization, outside
    # the measured rollout, and keep it across soft resets of this model.
    culler = make_pair()
    # Soft reset reuses the MJCF model, so restore fields episodes mutate.
    site_rgba_baseline = np.array(env.sim.model.site_rgba, copy=True)
    # Reset settling steps must not advance LIBERO-Mem subgoals.
    track_subgoals = False

    def _advance(action):
        obs, reward, done, info = env.step(action)
        if is_libero_mem and track_subgoals:
            progress = _update_subgoal_progress(env)
            done = progress["strict_success"]
            info = {**info, **progress}
        return obs, reward, done, info

    try:
        while True:
            try:
                cmd, data = p.recv()
            except EOFError:  # the pipe has been closed
                p.close()
                break
            if cmd == "step":
                env_return = _advance(data)
                if obs_bufs is not None:
                    _encode_obs(env_return[0], obs_bufs)
                    env_return = (None, *env_return[1:])
                p.send(env_return)
            elif cmd in ("step_chunk", "split_step_chunk", "culled_step_chunk"):
                # Only the last observation crosses the pipe. Snapshot metadata
                # before the simulator can reuse a mutable info dictionary.
                transitions = []
                mode = (
                    _split_osc_step(env) if cmd != "step_chunk" else nullcontext(False)
                )
                with mode as used:
                    _set_camera_rendering(env, False)
                    try:
                        for action in data[:-1]:
                            _, _, done, info = _advance(action)
                            transitions.append(copy.deepcopy((done, info)))
                    finally:
                        _set_camera_rendering(env, True)
                    if cmd == "culled_step_chunk":
                        from rlinf.envs.sim.libero.mesh_culling import MeshCuller

                        ctx = env.sim._render_context_offscreen
                        if culler is None or culler.ctx is not ctx:
                            close_pair()
                            culler = (
                                make_pair() if parallel_cameras else MeshCuller(ctx)
                            )
                        render = culler.capture()
                    else:
                        render = nullcontext()
                    with render as counters:
                        obs, _, done, info = _advance(data[-1])
                    transitions.append((done, info))
                if static_mesh_faces and cmd == "culled_step_chunk":
                    counters = [*counters, *culler.main.face_stats]
                if resize_policy_images:
                    from rlinf.envs.sim.libero.utils import resize_policy_pair

                    obs = resize_policy_pair(obs, verify=verify_resize)
                    counters = [*counters, 1, int(verify_resize)]
                    verify_resize = False
                p.send((obs, transitions, used, counters))
            elif cmd == "reset":
                verify_resize = True
                track_subgoals = False
                soft_reset = bool(data.pop("soft_reset", False))
                if soft_reset:
                    rob = getattr(env, "env", env)
                    while hasattr(rob, "env"):
                        rob = rob.env
                    prev_hard_reset = rob.hard_reset
                    rob.hard_reset = False
                    env.sim.model.site_rgba[:] = site_rgba_baseline
                try:
                    retval = env.reset(**data)
                finally:
                    if soft_reset:
                        rob.hard_reset = prev_hard_reset
                reset_returns_info = (
                    isinstance(retval, (tuple, list))
                    and len(retval) == 2
                    and isinstance(retval[1], dict)
                )
                if reset_returns_info:
                    obs, info = retval
                else:
                    obs = retval
                if obs_bufs is not None:
                    _encode_obs(obs, obs_bufs)
                    obs = None
                if reset_returns_info:
                    p.send((obs, info))
                else:
                    p.send(obs)
            elif cmd == "close":
                close_pair()
                p.send(env.close())
                p.close()
                break
            elif cmd == "render":
                p.send(env.render(**data) if hasattr(env, "render") else None)
            elif cmd == "seed":
                if hasattr(env, "seed"):
                    p.send(env.seed(data))
                else:
                    env.reset(seed=data)
                    p.send(None)
            elif cmd == "getattr":
                p.send(getattr(env, data) if hasattr(env, data) else None)
            elif cmd == "setattr":
                setattr(env.unwrapped, data["key"], data["value"])
            elif cmd == "check_success":
                p.send(env.check_success())
            elif cmd == "get_segmentation_of_interest":
                p.send(env.get_segmentation_of_interest(data))
            elif cmd == "get_sim_state":
                p.send(env.get_sim_state())
            elif cmd == "object_state":
                p.send(object_state(env))
            elif cmd == "set_init_state":
                obs = env.set_init_state(data)
                p.send(obs)
            elif cmd == "reconfigure":
                OffScreenRenderEnv = import_libero_module("envs").OffScreenRenderEnv
                close_pair()
                culler = None
                env.close()
                seed = data.pop("seed")
                env = OffScreenRenderEnv(**data)
                env.seed(seed)
                culler = make_pair()
                site_rgba_baseline = np.array(env.sim.model.site_rgba, copy=True)
                track_subgoals = False
                p.send(None)
            elif cmd == "reset_memory_progress":
                core = env.env
                core.reset_subgoal_progress()
                # LIBERO-Mem 0eee0def workaround: reset leaves the overshoot latch set.
                core._overshot = False
                track_subgoals = True
                p.send(None)
            elif cmd == "get_camera_meta":
                # Compute camera intrinsics/extrinsics and depth near/far
                # from the robosuite sim, which is only reachable inside the
                # worker subprocess.  Returns picklable lists/floats so the
                # driver can back-project pixels to world without GT poses.
                from robosuite.utils import camera_utils

                rob = getattr(env, "env", env)
                while hasattr(rob, "env"):
                    rob = rob.env
                sim = rob.sim
                cam = data.get("camera_name", "agentview")
                h = int(data.get("height", 256))
                w = int(data.get("width", 256))
                K = camera_utils.get_camera_intrinsic_matrix(sim, cam, h, w)
                E = camera_utils.get_camera_extrinsic_matrix(sim, cam)
                extent = float(sim.model.stat.extent)
                near = float(sim.model.vis.map.znear) * extent
                far = float(sim.model.vis.map.zfar) * extent
                p.send(
                    {
                        "camera_name": cam,
                        "height": h,
                        "width": w,
                        "intrinsic_K": K.tolist(),
                        "extrinsic_cam2world": E.tolist(),
                        "depth_near": near,
                        "depth_far": far,
                    }
                )
            elif cmd == "render_camera":
                rob = getattr(env, "env", env)
                while hasattr(rob, "env"):
                    rob = rob.env
                sim = rob.sim
                cam = data.get("camera_name", "agentview")
                h = int(data.get("height", 1024))
                w = int(data.get("width", 1024))
                depth = bool(data.get("depth", False))
                p.send(
                    sim.render(
                        width=w,
                        height=h,
                        camera_name=cam,
                        depth=depth,
                    )
                )
            elif cmd == "set_camera_rendering":
                _set_camera_rendering(env, data)
                p.send(None)
            else:
                p.close()
                raise NotImplementedError
    except KeyboardInterrupt:
        p.close()
    finally:
        close_pair()


class ReconfigureSubprocEnvWorker(SubprocEnvWorker):
    def __init__(
        self,
        env_fn: Callable[[], gym.Env],
        share_memory: bool = False,
        is_libero_mem: bool = False,
        parallel_cameras: bool = False,
        static_mesh_faces: bool = False,
        resize_policy_images: bool = False,
    ):
        ctx = multiprocessing.get_context("spawn")
        self.parent_remote, self.child_remote = ctx.Pipe()
        self.share_memory = share_memory
        self.buffer: Optional[Union[dict, tuple, ShArray]] = None
        if self.share_memory:
            dummy = env_fn()
            obs_space = dummy.observation_space
            dummy.close()
            del dummy
            self.buffer = _setup_buf(obs_space)
        args = (
            self.parent_remote,
            self.child_remote,
            CloudpickleWrapper(env_fn),
            self.buffer,
            is_libero_mem,
            parallel_cameras,
            static_mesh_faces,
            resize_policy_images,
        )
        self.process = ctx.Process(target=_worker, args=args, daemon=True)
        self.process.start()
        self.child_remote.close()
        EnvWorker.__init__(self, env_fn)

    def reconfigure_env_fn(self, env_fn_param):
        self.parent_remote.send(["reconfigure", env_fn_param])
        return self.parent_remote.recv()


class ReconfigureSubprocEnv(SubprocVectorEnv):
    """Run reconfigurable simulators in subprocesses.

    ``is_libero_mem`` selects ordered subgoal tracking in the worker that owns
    each simulator; visual observation history is managed by ``LiberoEnv``.
    """

    def __init__(
        self,
        env_fns: list[Callable[[], gym.Env]],
        is_libero_mem: bool = False,
        split_step: bool = False,
        cull_meshes: bool = False,
        parallel_cameras: bool = False,
        static_mesh_faces: bool = False,
        resize_policy_images: bool = False,
        **kwargs: Any,
    ) -> None:
        self.split_step = split_step
        self.cull_meshes = cull_meshes
        self.parallel_cameras = parallel_cameras
        self.static_mesh_faces = static_mesh_faces
        if resize_policy_images and (
            is_libero_mem
            or not (
                split_step and cull_meshes and parallel_cameras and static_mesh_faces
            )
        ):
            raise ValueError("Pre-resize requires standard LIBERO paired cameras")
        self.resize_policy_images = resize_policy_images
        self.resize_batches = 0

        def worker_fn(fn: Callable[[], gym.Env]) -> ReconfigureSubprocEnvWorker:
            return ReconfigureSubprocEnvWorker(
                fn,
                share_memory=False,
                is_libero_mem=is_libero_mem,
                parallel_cameras=parallel_cameras,
                static_mesh_faces=static_mesh_faces,
                resize_policy_images=resize_policy_images,
            )

        BaseVectorEnv.__init__(self, env_fns, worker_fn, **kwargs)

    def reconfigure_env_fns(self, env_fns, id=None):
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)

        for j, i in enumerate(id):
            self.workers[i].reconfigure_env_fn(env_fns[j])

    def reset(self, id=None, **kwargs):
        """Reset environments without rebuilding each simulator's MJCF model."""
        return super().reset(id=id, soft_reset=True, **kwargs)

    def reset_memory_progress(self, id=None):
        """Start goal tracking after reset settling has completed."""
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        for i in id:
            self.workers[i].parent_remote.send(["reset_memory_progress", None])
        for i in id:
            self.workers[i].parent_remote.recv()

    def step_chunk(
        self, actions: np.ndarray
    ) -> Iterator[tuple[np.ndarray | None, np.ndarray, np.ndarray]]:
        """Step all simulators once per action, returning only the final image.

        Yields:
            Observations (None before the last step), done flags, and info for
            each control step, in the same environment order as step().
        """
        self._assert_is_not_closed()
        command = "split_step_chunk" if self.split_step else "step_chunk"
        if self.cull_meshes:
            command = "culled_step_chunk"
        for worker, chunk in zip(self.workers, actions, strict=True):
            worker.parent_remote.send((command, chunk))

        # Drain ready pipes first so a slow simulator cannot block image
        # transfer from workers that have already finished.
        pending = {w.parent_remote: i for i, w in enumerate(self.workers)}
        replies = [None] * len(self.workers)
        while pending:
            for pipe in connection.wait(pending):
                replies[pending.pop(pipe)] = pipe.recv()
        observations, trajectories, used, counters = zip(*replies, strict=True)
        if self.split_step:
            from rlinf.utils.logging import get_logger

            get_logger().info(
                "MuJoCo split active=%d batch=%d actions=%d",
                sum(used),
                len(used),
                actions.shape[1],
            )
            if self.cull_meshes:
                totals = list(map(sum, zip(*counters, strict=True)))
                get_logger().info(
                    "OSMesa cull frames=%d changed=%d meshes=%d triangles=%d checked=%d mismatches=%d",
                    *totals[:6],
                )
                if self.parallel_cameras:
                    get_logger().info(
                        "OSMesa parallel pairs=%d checked=%d mismatches=%d",
                        *totals[6:9],
                    )
                    if self.static_mesh_faces:
                        get_logger().info(
                            "OSMesa static frames=%d triangles=%d", *totals[9:11]
                        )
                if self.resize_policy_images:
                    if len(totals) != 13 or totals[11] != len(observations):
                        raise RuntimeError("Incomplete resized camera batch")
                    get_logger().info(
                        "Policy resize chunk=%d pairs=%d verified=%d",
                        self.resize_batches,
                        totals[11],
                        totals[12],
                    )
                    self.resize_batches += 1
        last = actions.shape[1] - 1
        for step, records in enumerate(zip(*trajectories, strict=True)):
            dones, infos = zip(*records, strict=True)
            for env_id, info in enumerate(infos):
                info["env_id"] = env_id
            obs = np.stack(observations) if step == last else None
            yield obs, np.stack(dones), np.stack(infos)

    def set_camera_rendering(self, enabled: bool, id=None):
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        for i in id:
            self.workers[i].parent_remote.send(["set_camera_rendering", enabled])
        for i in id:
            self.workers[i].parent_remote.recv()

    def object_states(self) -> list[dict]:
        """Read the task-object state of every subprocess."""
        for worker in self.workers:
            worker.parent_remote.send(["object_state", None])
        return [worker.parent_remote.recv() for worker in self.workers]
