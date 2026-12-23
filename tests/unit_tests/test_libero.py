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

"""LIBERO observations, episode history, grouped resets, and ART features."""

import importlib
import sys
from collections import deque
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.envs.sim.libero.utils import get_libero_image, get_libero_wrist_image


@pytest.mark.parametrize("extract_image", [get_libero_image, get_libero_wrist_image])
@pytest.mark.parametrize("is_libero_mem", [False, True])
def test_libero_camera_orientation(extract_image, is_libero_mem):
    image = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
    obs = {"agentview_image": image, "robot0_eye_in_hand_image": image}

    actual = extract_image(obs, is_libero_mem=is_libero_mem)

    expected = image[::-1] if is_libero_mem else image[::-1, ::-1]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(extract_image(obs), image[::-1, ::-1])


@pytest.fixture(params=[torch.uint8, torch.float32])
def libero_history_env(request):
    pytest.importorskip("gym")
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    env = LiberoEnv.__new__(LiberoEnv)
    env.num_envs = 2
    env.art_cluster_states = False
    env.history_length = 3
    env.history_stride = 2
    env.history_fps = 20.0
    env._elapsed_steps = np.zeros(2, dtype=np.int32)
    env._observation_history = [deque(maxlen=5), deque(maxlen=5)]
    for step in range(7):
        env._elapsed_steps[:] = step
        env._append_history(
            {
                "main_images": torch.full((2, 2, 2, 3), step, dtype=request.param),
                "wrist_images": torch.full(
                    (2, 2, 2, 3), step + 10, dtype=request.param
                ),
            },
            range(2),
        )
    return env


@pytest.mark.parametrize("history_length", [1, 3])
def test_libero_history_sampling_after_rollover(libero_history_env, history_length):
    libero_history_env.history_length = history_length
    history = libero_history_env._get_history_obs()
    expected_steps = [6] if history_length == 1 else [2, 4, 6]
    expected_offsets = [0.0] if history_length == 1 else [-0.2, -0.1, 0.0]

    assert history["main_images"][0, :, 0, 0, 0].tolist() == expected_steps
    assert history["wrist_images"][0, :, 0, 0, 0].tolist() == [
        step + 10 for step in expected_steps
    ]
    assert history["frame_mask"].tolist() == [[True] * history_length] * 2
    torch.testing.assert_close(
        history["time_offsets"], torch.tensor([expected_offsets] * 2)
    )
    assert all(value.is_contiguous() for value in history.values())
    assert (
        history["main_images"].dtype
        == libero_history_env._observation_history[0][-1][0].dtype
    )
    history["main_images"].zero_()
    assert libero_history_env._observation_history[0][-1][0][0, 0, 0] == 6


def test_libero_partial_reset_preserves_other_histories(libero_history_env):
    env = libero_history_env
    env._is_start = False
    env.is_eval = True
    env.is_libero_mem = True
    env.short_memory = {"num_frames": 3, "stride": 2, "fps": 20}
    env.cfg = OmegaConf.create({"num_steps_wait": 1, "reset_gripper_open": True})
    env.seed = 0
    env.cumsum_trial_id_bins = [2]
    env.task_ids = np.array([0, 0])
    env.trial_ids = np.array([0, 1])
    env.task_descriptions = ["task", "task"]
    env.prev_step_reward = np.zeros(2)
    env._init_metrics()
    image_dtype = env._observation_history[0][-1][0].numpy().dtype
    raw_obs = {
        "agentview_image": np.full((2, 2, 3), 9, dtype=image_dtype),
        "robot0_eye_in_hand_image": np.full((2, 2, 3), 19, dtype=image_dtype),
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "robot0_gripper_qpos": np.zeros(2),
    }
    env.current_raw_obs = [raw_obs.copy(), raw_obs.copy()]
    env.task_suite = Mock()
    env.task_suite.get_task_init_states.return_value = [np.zeros(1), np.zeros(1)]
    env.env = Mock()
    env.env.step.return_value = ([raw_obs], [0.0], [False], [{}])

    before = env._get_history_obs()
    obs, _ = env.reset(env_idx=[0], reset_state_ids=[0])

    assert obs["history"]["frame_mask"][0].tolist() == [False, False, True]
    assert obs["history"]["main_images"][0, :, 0, 0, 0].tolist() == [0, 0, 9]
    assert obs["history"]["wrist_images"][0, :, 0, 0, 0].tolist() == [0, 0, 19]
    torch.testing.assert_close(obs["history"]["time_offsets"][0], torch.zeros(3))
    for key in before:
        torch.testing.assert_close(obs["history"][key][1], before[key][1])

    assert before["main_images"][0, :, 0, 0, 0].tolist() == [2, 4, 6]
    assert before["frame_mask"][0].tolist() == [True, True, True]


@pytest.mark.parametrize(
    "variant,available,packages",
    [
        ("standard", "libero.libero", ["libero.libero"]),
        (
            "standard",
            "liberopro.liberopro",
            ["libero.libero", "liberopro.liberopro"],
        ),
        (
            "standard",
            "liberoplus.liberoplus",
            ["libero.libero", "liberopro.liberopro", "liberoplus.liberoplus"],
        ),
        ("pro", "liberopro.liberopro", ["liberopro.liberopro"]),
        ("pro", "libero.libero", ["liberopro.liberopro", "libero.libero"]),
        ("plus", "liberoplus.liberoplus", ["liberoplus.liberoplus"]),
        ("plus", "libero.libero", ["liberoplus.liberoplus", "libero.libero"]),
    ],
)
def test_libero_import_uses_variant_order(monkeypatch, variant, available, packages):
    from types import ModuleType

    from rlinf.envs.sim.libero import utils

    selected = ModuleType(f"{available}.benchmark")
    attempted = []

    def import_module(name):
        attempted.append(name)
        if name != selected.__name__:
            raise ImportError(name)
        return selected

    monkeypatch.setattr(utils, "libero_type", variant)
    monkeypatch.setattr(utils, "import_module", import_module)

    assert utils.import_libero_module("benchmark") is selected
    assert attempted == [f"{package}.benchmark" for package in packages]


@pytest.mark.parametrize(
    "variant,packages",
    [
        ("standard", ["libero.libero", "liberopro.liberopro", "liberoplus.liberoplus"]),
        ("pro", ["liberopro.liberopro", "libero.libero"]),
        ("plus", ["liberoplus.liberoplus", "libero.libero"]),
    ],
)
def test_libero_import_limits_fallbacks(monkeypatch, variant, packages):
    from rlinf.envs.sim.libero import utils

    attempted = []

    def import_module(name):
        attempted.append(name)
        raise ImportError(name)

    monkeypatch.setattr(utils, "libero_type", variant)
    monkeypatch.setattr(utils, "import_module", import_module)

    with pytest.raises(ImportError, match="Cannot import LIBERO envs"):
        utils.import_libero_module("envs")
    assert attempted == [f"{package}.envs" for package in packages]


@pytest.fixture(scope="module")
def libero_reset_env(tmp_path_factory):
    pytest.importorskip("gym")
    # Only replace the external simulator and asset package. Physical modules
    # let spawned workers import the same fake; RLinf's vector path stays real.
    root = tmp_path_factory.mktemp("libero_vendor")
    package = root / "libero" / "libero"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("")
    (package / "__init__.py").write_text(
        "from pathlib import Path\n"
        "def get_libero_path(name):\n"
        "    return str(Path(__file__).parent)\n"
    )
    (package / "benchmark.py").write_text(
        "from types import SimpleNamespace\n"
        "import numpy as np\n"
        "class Benchmark:\n"
        "    def get_task(self, task_id):\n"
        "        return SimpleNamespace(problem_folder='spatial',\n"
        "            bddl_file='task.bddl', language='move the object')\n"
        "    def get_task_init_states(self, task_id):\n"
        "        return np.arange(6).reshape(3, 2)\n"
    )
    (package / "envs.py").write_text(
        """
import gym
import numpy as np

class _Observable:
    def __init__(self):
        self._enabled = True

class _Model:
    def __init__(self):
        self.site_rgba = np.zeros((1, 4))

class _Sim:
    def __init__(self):
        self.model = _Model()

class OffScreenRenderEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(2,))
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,))

    def __init__(self, **kwargs):
        self.hard_reset = True
        self.fixture_pos = np.zeros(3)
        self.dynamic_state = np.zeros(2)
        self.sim = _Sim()
        self._observables = {
            "agentview_image": _Observable(),
            "robot0_eye_in_hand_image": _Observable(),
        }

    def seed(self, seed):
        self.reset_seed = seed
        self.rng = np.random.default_rng(seed)
        return [seed]

    def reset(self):
        self.last_reset_hard_reset = self.hard_reset
        self.cameras_enabled_during_reset = any(
            obs._enabled for obs in self._observables.values()
        )
        self.sim.model.site_rgba += 1.0
        self.last_site_rgba = float(self.sim.model.site_rgba[0, 0])
        self.fixture_pos = self.rng.uniform(size=3)
        self.dynamic_state = np.zeros(2)
        return self.dynamic_state.copy()

    def set_init_state(self, state):
        # Like LIBERO, restoring dynamic state leaves fixture poses alone.
        self.dynamic_state = np.array(state, copy=True)
        return self.dynamic_state.copy()
"""
    )
    module_names = (
        "libero",
        "rlinf.envs.sim.libero.libero_env",
        "rlinf.envs.sim.libero.utils",
        "rlinf.envs.sim.libero.venv",
    )
    original_modules = set(sys.modules)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(root))
        patch.setenv("LIBERO_TYPE", "standard")
        cls = importlib.import_module("rlinf.envs.sim.libero.libero_env").LiberoEnv
        benchmark = importlib.import_module("libero.libero.benchmark").Benchmark
        env = cls.__new__(cls)
        # Supply benchmark metadata without real assets or rendering. All reset
        # methods, seed expansion and subprocess IPC use the production classes.
        env.cfg = OmegaConf.create(
            {"task_suite_name": "libero_spatial", "init_params": {}}
        )
        env.num_envs = 4
        env.group_size = 2
        env.is_libero_mem = False
        env.short_memory = None
        env.seed = 42
        env.task_ids = np.zeros(env.num_envs, dtype=int)
        env.trial_ids = np.zeros(env.num_envs, dtype=int)
        env.cumsum_trial_id_bins = np.array([3])
        env.task_suite = benchmark()
        env._init_env()
        try:
            yield env
        finally:
            env.env.close()
            for name in set(sys.modules) - original_modules:
                if any(
                    name == prefix or name.startswith(prefix + ".")
                    for prefix in module_names
                ):
                    del sys.modules[name]


def test_same_task_reset_state_ids_stay_within_current_task(libero_reset_env):
    env = libero_reset_env
    env._generator = np.random.default_rng(0)
    env.task_ids = np.array([0, 1, 0, 1])
    env.cumsum_trial_id_bins = np.array([2, 5])

    ids = env.same_task_reset_state_ids(np.array([0, 1]))

    assert ids.shape == (2,)
    assert 0 <= ids[0] < 2
    assert 2 <= ids[1] < 5


def test_art_grouped_reset_matches_static_fixtures(libero_reset_env):
    env = libero_reset_env
    env.cfg.art_grouped_reset = True
    env.is_eval = False
    env._reconfigure(np.zeros(4, dtype=int), np.arange(4))

    assert env.env.get_env_attr("reset_seed") == [168, 168, 170, 170]
    assert env.env.get_env_attr("last_reset_hard_reset") == [False] * 4
    assert env.env.get_env_attr("hard_reset") == [True] * 4
    assert env.env.get_env_attr("cameras_enabled_during_reset") == [False] * 4
    assert env.env.get_env_attr("last_site_rgba") == [1.0] * 4
    fixtures = env.env.get_env_attr("fixture_pos")
    np.testing.assert_array_equal(fixtures[0], fixtures[1])
    np.testing.assert_array_equal(fixtures[2], fixtures[3])
    assert not np.array_equal(fixtures[0], fixtures[2])
    for state in env.env.get_env_attr("dynamic_state"):
        np.testing.assert_array_equal(state, [0, 1])

    # Partial/reordered resets retain absolute environment group membership.
    env._reconfigure(np.array([1, 1]), np.array([3, 2]))
    assert env.env.get_env_attr("reset_seed") == [84, 84, 86, 86]
    fixtures = env.env.get_env_attr("fixture_pos")
    np.testing.assert_array_equal(fixtures[2], fixtures[3])
    for state in env.env.get_env_attr("dynamic_state", id=[2, 3]):
        np.testing.assert_array_equal(state, [2, 3])


@pytest.mark.parametrize("grouped,is_eval", [(False, False), (True, True)])
def test_other_libero_modes_keep_independent_reset_seeds(
    libero_reset_env, grouped, is_eval
):
    env = libero_reset_env
    env.cfg.art_grouped_reset = grouped
    env.is_eval = is_eval
    env._reconfigure(np.zeros(4, dtype=int), np.arange(4))

    assert env.env.get_env_attr("reset_seed") == [168, 169, 170, 171]
    fixtures = env.env.get_env_attr("fixture_pos")
    assert not np.array_equal(fixtures[0], fixtures[1])

    env._reconfigure(np.array([1, 1]), np.array([3, 2]))
    assert env.env.get_env_attr("reset_seed") == [84, 85, 86, 87]


def test_art_cluster_features_measure_full_eef_and_object_rotations():
    from rlinf.envs.sim.libero.art_state import ART_ANGLE_UNIT_RAD, cluster_features

    state = {
        "object_position": np.zeros(3),
        "goal_position": np.ones(3) * 0.01,
        "object_quaternion": np.array([1.0, 0.0, 0.0, 0.0]),
        "eef_position": np.ones(3) * 0.02,
        "eef_rotation": np.eye(3),
    }
    baseline = cluster_features(state, np.array([0.01, -0.01]), 20)
    assert baseline.shape == (26,)
    np.testing.assert_allclose(baseline[:6], [2, 2, 2, -1, -1, -1])
    np.testing.assert_allclose(baseline[-2:], [2, 1])
    for angle in np.radians([10, 45, 60, 90, 180]):
        c, s = np.cos(angle), np.sin(angle)
        for axis in range(3):
            rotation = np.eye(3)
            i, j = (axis + 1) % 3, (axis + 2) % 3
            rotation[i, i] = rotation[j, j] = c
            rotation[i, j], rotation[j, i] = -s, s
            quaternion = np.zeros(4)
            quaternion[0], quaternion[axis + 1] = np.cos(angle / 2), np.sin(angle / 2)
            expected = 2 * np.sin(angle / 2) / ART_ANGLE_UNIT_RAD
            for key, value in (
                ("eef_rotation", rotation),
                ("object_quaternion", quaternion),
            ):
                feature = cluster_features(
                    dict(state, **{key: value}), np.array([0.01, -0.01]), 20
                )
                np.testing.assert_allclose(np.linalg.norm(feature - baseline), expected)
                if key == "object_quaternion":
                    np.testing.assert_allclose(
                        feature,
                        cluster_features(
                            dict(state, object_quaternion=-quaternion),
                            np.array([0.01, -0.01]),
                            20,
                        ),
                    )


def test_art_cluster_observations_carry_policy_owned_inputs():
    pytest.importorskip("gym")
    from rlinf.envs.sim.libero.art_state import ART_PHASES
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    state = {
        "phase": "free",
        "object_position": np.zeros(3),
        "goal_position": np.ones(3) * 0.01,
        "object_quaternion": np.array([1.0, 0.0, 0.0, 0.0]),
        "eef_position": np.ones(3) * 0.02,
        "eef_rotation": np.eye(3),
    }
    env = LiberoEnv.__new__(LiberoEnv)
    env.env = Mock()
    env.env.object_states.return_value = [state, state]
    env.cfg = OmegaConf.create({"max_episode_steps": 240})
    env._elapsed_steps = np.array([0, 25])
    env.task_ids = np.array([6, 7])
    env.current_raw_obs = [
        {"robot0_gripper_qpos": np.array([0.01, -0.01])} for _ in range(2)
    ]
    obs = {"states": torch.zeros(2, 8)}
    env._add_art_cluster_states(obs)
    assert set(obs) == {"states", "policy_inputs"}
    features = obs["policy_inputs"]["art_cluster_features"]
    assert features.shape == (2, 26)
    torch.testing.assert_close(features[:, -1], torch.tensor([12.0, 10.75]))
    assert obs["policy_inputs"]["art_cluster_bucket"].tolist() == [
        6 * len(ART_PHASES),
        7 * len(ART_PHASES),
    ]


@pytest.mark.parametrize("num_trials", [2, 3, 4])
def test_libero_eval_keeps_exhausted_slots_reset_without_recounting(
    monkeypatch, num_trials
):
    gym = pytest.importorskip("gym")
    from rlinf.envs.sim.libero.libero_env import LiberoEnv
    from rlinf.envs.venv.venv import DummyVectorEnv

    raw_obs = {
        "agentview_image": np.zeros((2, 2, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": np.zeros((2, 2, 3), dtype=np.uint8),
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "robot0_gripper_qpos": np.zeros(2),
    }

    class Simulator(gym.Env):
        def seed(self, seed):
            return [seed]

        def reset(self):
            self.timestep = 0
            return raw_obs

        def set_init_state(self, state):
            self.trial = int(state[0])
            return raw_obs

        def step(self, action):
            if self.timestep >= 8:
                raise ValueError("executing action in terminated episode")
            self.timestep += 1
            success = self.trial % 2 == 0 and self.timestep >= 3
            return raw_obs, float(success), success, {}

    monkeypatch.setenv("LIBERO_TYPE", "standard")
    env = LiberoEnv.__new__(LiberoEnv)
    env.cfg = OmegaConf.create(
        {
            "num_steps_wait": 1,
            "reset_gripper_open": True,
            "max_episode_steps": 2,
            "reward_coef": 1,
        }
    )
    env.num_envs = 2
    env.art_cluster_states = False
    env.seed = env.start_idx = 0
    env.is_eval = env.auto_reset = env.ignore_terminations = True
    env.is_start = env.is_libero_mem = env.use_rel_reward = env.use_step_penalty = False
    env.skip_intermediate_renders = False
    env.short_memory = env.specific_reset_id = env.current_raw_obs = None
    env._eval_reset_pool = np.arange(2, num_trials)
    env.reset_state_ids = np.array([0, 1])
    env.trial_ids = env.reset_state_ids.copy()
    env.cumsum_trial_id_bins = np.array([num_trials])
    env.task_ids = np.array([0, 0])
    env.task_descriptions = ["task", "task"]
    env.task_suite = Mock()
    env.task_suite.get_task_init_states.return_value = np.arange(num_trials)[:, None]
    env.prev_step_reward = np.zeros(2)
    env._elapsed_steps = np.zeros(2, dtype=np.int32)
    env._init_metrics()

    class _CameraDummyVectorEnv(DummyVectorEnv):
        def set_camera_rendering(self, enabled: bool, id=None) -> None:
            """Mirror the production vector env interface for the reset path."""
            self.camera_calls.append(enabled)

    env.env = _CameraDummyVectorEnv([Simulator, Simulator])
    env.env.camera_calls = []

    counts = []
    try:
        env.reset(reset_state_ids=env.reset_state_ids)
        assert env.env.camera_calls[-1] is True
        for _ in range(6):
            _, _, terminations, truncations, infos = env.chunk_step(np.zeros((2, 2, 7)))
            counted = (terminations | truncations).any(dim=1)
            counts.append(int(counted.sum()))
            np.testing.assert_array_equal(infos[-1]["_final_info"], counted.numpy())
    finally:
        env.env.close()

    assert counts == [2, num_trials - 2, 0, 0, 0, 0]
    assert env._eval_seen_trials == {(0, trial) for trial in range(num_trials)}
    assert env._task_success_stats == {
        0: {"total": num_trials, "success": (num_trials + 1) // 2}
    }


def test_libero_chunk_preserves_control_steps_and_env_order():
    """One pipe request must preserve transient successes and camera state."""
    from types import SimpleNamespace

    from rlinf.envs.sim.libero.venv import ReconfigureSubprocEnv

    class Simulator:
        def __init__(self):
            self.sim = SimpleNamespace(model=SimpleNamespace(site_rgba=np.zeros(4)))
            self.camera = SimpleNamespace(_enabled=True)
            self._observables = {"agentview_image": self.camera}
            self.info = {}
            self.count = 0

        def step(self, action):
            self.count += 1
            self.info.update(count=self.count, rendered=self.camera._enabled)
            obs = {"position": int(action[0])}
            return obs, 0.0, bool(action[0] == 2), self.info

        def close(self):
            pass

    env = ReconfigureSubprocEnv([Simulator, Simulator])
    try:
        steps = list(env.step_chunk(np.array([[[1], [2], [3]], [[2], [4], [5]]])))
        assert len(steps) == 3
        for i, (obs, done, infos) in enumerate(steps):
            assert [x["env_id"] for x in infos] == [0, 1]
            assert [x["count"] for x in infos] == [i + 1] * 2
            assert [x["rendered"] for x in infos] == [i == 2] * 2
            np.testing.assert_array_equal(done, [i == 1, i == 0])
            if i < 2:
                assert obs is None
            else:
                assert [x["position"] for x in obs] == [3, 5]
        _, _, _, infos = env.step(np.array([[0], [1]]))
        assert all(x["rendered"] and x["count"] == 4 for x in infos)
    finally:
        env.close()


def _osc_simulator():
    from types import SimpleNamespace

    mj = pytest.importorskip("mujoco")

    class Sim:
        def __init__(self):
            m = mj.MjModel.from_xml_string(
                '<mujoco><worldbody><body><joint type="slide" name="x"/>'
                '<geom type="sphere" size=".1"/></body></worldbody>'
                '<actuator><motor joint="x"/></actuator></mujoco>'
            )
            self.model = SimpleNamespace(_model=m)
            self.data = SimpleNamespace(_data=mj.MjData(m))

        def forward(self):
            mj.mj_forward(self.model._model, self.data._data)

        def step(self):
            mj.mj_step(self.model._model, self.data._data)

    sim = Sim()
    controller = SimpleNamespace(name="OSC_POSE", sim=sim)
    return SimpleNamespace(
        sim=sim, env=SimpleNamespace(robots=[SimpleNamespace(controller=controller)])
    )


def test_libero_split_step_keeps_euler_dynamics():
    from rlinf.envs.sim.libero.venv import _split_osc_step

    ref, fast = _osc_simulator(), _osc_simulator()
    with _split_osc_step(fast) as used:
        assert used
        for force in np.linspace(-1.0, 1.0, 25):
            for sim in (ref.sim, fast.sim):
                sim.forward()
                sim.forward()
                sim.data._data.ctrl[:] = force
                sim.step()
            a, b = ref.sim.data._data, fast.sim.data._data
            np.testing.assert_array_equal(a.qpos, b.qpos)
            np.testing.assert_array_equal(a.qvel, b.qvel)
            assert a.time == b.time
    assert "forward" not in vars(fast.sim) and "step" not in vars(fast.sim)


@pytest.mark.parametrize("reason", ["controller", "integrator", "exception"])
def test_libero_split_step_guard_and_restore(reason):
    from rlinf.envs.sim.libero.venv import _split_osc_step

    env = _osc_simulator()
    if reason == "controller":
        env.env.robots[0].controller.name = "JOINT_VELOCITY"
    if reason == "integrator":
        import mujoco

        env.sim.model._model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    if reason == "exception":
        with pytest.raises(RuntimeError, match="before integration"):
            with _split_osc_step(env) as used:
                assert used
                env.sim.step()
    else:
        with _split_osc_step(env) as used:
            assert not used
            env.sim.forward()
            env.sim.step()
    assert "forward" not in vars(env.sim) and "step" not in vars(env.sim)


@pytest.mark.parametrize(
    "xyz, hidden",
    [
        ((0.0, 0.0, -2.0), False),
        ((2.05, 0.0, -2.0), False),
        ((3.0, 0.0, -2.0), True),
        ((-3.0, 0.0, -2.0), True),
        ((0.0, 3.0, -2.0), True),
        ((0.0, -3.0, -2.0), True),
        ((0.0, 0.0, 1.0), True),
        ((0.0, 0.0, -12.0), True),
    ],
)
def test_libero_mesh_frustum(xyz, hidden):
    mj = pytest.importorskip("mujoco")
    from rlinf.envs.sim.libero.mesh_culling import _outside, _planes

    cam = mj.MjvGLCamera()
    cam.pos[:] = 0
    cam.forward[:] = [0, 0, -1]
    cam.up[:] = [0, 1, 0]
    cam.frustum_top, cam.frustum_bottom = 1.0, -1.0
    cam.frustum_near, cam.frustum_far = 1.0, 10.0
    cam.frustum_center, cam.frustum_width = 0.0, 0.0
    geom = mj.MjvGeom()
    geom.mat[:] = np.eye(3)
    geom.pos[:] = xyz
    box = np.array([0.0, 0.0, 0.0, 0.1, 0.1, 0.1])
    assert bool(_outside(geom, box, cam.pos, *_planes(cam, 1.0))) == hidden


def test_libero_mesh_reflection_and_shadow_guard():
    mj = pytest.importorskip("mujoco")
    from rlinf.envs.sim.libero.mesh_culling import _outside, _reflections, _visible_pass

    model = mj.MjModel.from_xml_string("<mujoco/>")
    scene = mj.MjvScene(model, maxgeom=4)
    scene.ngeom = 1
    mirror = scene.geoms[0]
    mirror.reflectance = 0.5
    mirror.type = mj.mjtGeom.mjGEOM_BOX
    mirror.pos[:] = (0.0, 0.0, -0.1)
    mirror.mat[:] = np.eye(3)
    mirror.size[:] = (0.2, 0.2, 0.1)
    mirror.dataid = -1
    scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 1
    (view,) = _reflections(scene, np.array([0.0, 0.0, 1.0]))
    obj = mj.MjvGeom()
    obj.mat[:] = np.eye(3)
    box = np.array([0, 0, 0, 0.02, 0.02, 0.02])
    obj.pos[:] = (0.0, 0.0, 2.0)
    assert not _outside(obj, box, *view)
    obj.pos[:] = (2.0, 0.0, 2.0)
    assert _outside(obj, box, *view)
    assert _reflections(scene, np.array([0.0, 0.0, 0.001])) is None
    mirror.type = mj.mjtGeom.mjGEOM_PLANE
    assert not _visible_pass(scene)
    mirror.reflectance = 0.0
    scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
    scene.nlight = 1
    scene.lights[0].castshadow = 1
    assert not _visible_pass(scene)


@pytest.mark.parametrize("changed", [False, True])
def test_libero_parallel_cameras_validate_and_release(monkeypatch, changed):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from rlinf.envs.sim.libero import camera_pair as cameras

    class Main:
        def __init__(self, ctx):
            self.stats = [0] * 6

        @contextmanager
        def capture(self):
            self.stats = [0] * 6
            yield self.stats

    released = []

    class Wrist:
        def __init__(self, ctx):
            pass

        def draw(self, w, h, cam, data, *args):
            return np.array([data.time + int(changed)]), [1, 0, 0, 0, 0, 0]

        def close(self):
            released.append(True)

    class Sim:
        def render(self, **opts):
            return np.array([data.time])

    monkeypatch.setattr(cameras, "MeshCuller", Main)
    monkeypatch.setattr(cameras, "_WristContext", Wrist)
    data = SimpleNamespace(time=1)
    sim = Sim()
    ctx = SimpleNamespace(
        sim=sim,
        model=SimpleNamespace(camera_name2id=lambda _: 1),
        data=SimpleNamespace(_data=data),
        vopt=None,
        pert=None,
        scn=SimpleNamespace(flags=np.arange(2)),
    )
    pair = cameras.CameraPair(ctx)
    try:
        for step in range(2):
            data.time = step + 3
            with pair.capture() as counters:
                sim.render(width=256, height=256, camera_name="agentview")
                image = sim.render(
                    width=256, height=256, camera_name="robot0_eye_in_hand"
                )
                assert image.item() == data.time
            assert "render" not in vars(sim)
            assert pair.pending is None
            assert counters[6:] == (
                [1, 1, int(changed)] if step == 0 else [int(not changed), 0, 0]
            )
        with pytest.raises(ValueError), pair.capture():
            sim.render(width=256, height=256, camera_name="agentview")
            raise ValueError("interrupted")
        assert pair.pending is None
        assert "render" not in vars(sim)
    finally:
        pair.close()
        pair.close()
    assert released == [True]


def test_static_mesh_keeps_grazing_faces_and_reflections():
    from rlinf.envs.sim.libero.static_mesh import _visible_faces

    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2], [0, 2, 1]])
    plane = np.array([[1.0, 0.0, 0.0]])
    direct = (np.array([0.0, 0.0, 1.0]), plane, np.array([-0.5]))
    reflected = (np.array([0.0, 0.0, -1.0]), plane, np.array([-1.03]))
    assert _visible_faces(vertices, faces, [direct]).tolist() == [True, False]
    assert _visible_faces(vertices, faces, [direct, reflected]).all()
    outside = (direct[0], plane, np.array([-1.011]))
    assert not _visible_faces(vertices, faces, [outside]).any()
    grazing = (np.array([0.0, 0.0, 0.01]), plane, np.array([-1.005]))
    assert _visible_faces(vertices, faces, [grazing]).all()


def test_static_mesh_restores_lists_and_guards_view(monkeypatch):
    from types import SimpleNamespace

    from rlinf.envs.sim.libero import static_mesh as static

    geom = SimpleNamespace(objid=3, pos=np.zeros(3), mat=np.eye(3))
    model = SimpleNamespace(nmesh=1, mesh_facenum=[52000])
    ctx = SimpleNamespace(
        con=SimpleNamespace(baseMesh=10, rangeMesh=2),
        scn=SimpleNamespace(flags=np.zeros(1)),
        model=SimpleNamespace(_model=model),
    )
    bank = static.StaticMeshBank()
    monkeypatch.setattr(static, "_candidates", lambda *_: {0: geom})

    def build(*args):
        bank.base, bank.saved = 30, 25000

    monkeypatch.setattr(bank, "_build", build)

    def draw(rect, scene, con):
        if con.baseMesh == 30:
            raise ValueError("draw failed")
        assert con.baseMesh == 10

    monkeypatch.setattr(static.mj, "mjr_render", draw)
    view = [(np.zeros(3), np.eye(3), np.zeros(3))]
    with pytest.raises(ValueError, match="draw failed"):
        bank.draw(ctx, None, view)
    assert ctx.con.baseMesh == 10
    geom.pos[0] += 1
    assert bank.draw(ctx, None, view) == 0
    geom.pos[0] -= 1
    view[0][0][2] += 1
    assert bank.draw(ctx, None, view) == 0


def test_static_mesh_bounds_across_mirror_resets():
    from rlinf.envs.sim.libero.static_mesh import _covered_planes, _visible_faces

    eye = np.array([0.0, 0.0, 1.0])
    xyz = np.array([[0.0, 3.0, 0.0], [0.01, 3.0, 0.0], [0.0, 3.01, 0.0]])
    faces = np.array([[0, 1, 2]])
    direct = (eye, np.array([[1.0, 0.0, 0.0]]), np.array([-2.0]))
    plane = np.array([[1.0, 0.0, 0.0]])

    def rotate(theta):
        return np.array([[np.cos(theta), np.sin(theta), 0.0]])

    assert _covered_planes([plane], [rotate(0.04)])
    assert not _covered_planes([plane], [rotate(0.08)])
    assert not _covered_planes([plane], [])
    assert not _covered_planes([plane], [np.full_like(plane, np.nan)])
    # A triangle outside the nominal reflected cone enters after reset.
    offset = np.array([-0.10])
    assert ((xyz - eye) @ plane.T + offset < -0.04).all()
    assert ((xyz - eye) @ rotate(0.04).T + offset > 0).all()
    assert _visible_faces(xyz, faces, [direct, (eye, plane, offset)]).all()
    assert not _visible_faces(
        xyz, faces, [direct, (eye, plane, np.array([-0.30]))]
    ).any()


@pytest.mark.parametrize("kind", ["valid", "shape", "dtype", "inverted"])
def test_libero_policy_resize(kind, monkeypatch):
    from openpi_client.image_tools import resize_with_pad

    from rlinf.envs.sim.libero import utils

    generator = np.random.default_rng(5417)
    raw = {
        k: generator.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        for k in ("agentview_image", "robot0_eye_in_hand_image")
    }
    before = {k: v.copy() for k, v in raw.items()}
    if kind == "shape":
        raw["agentview_image"] = raw["agentview_image"][:224, :224]
    if kind == "dtype":
        raw["robot0_eye_in_hand_image"] = raw["robot0_eye_in_hand_image"].astype(
            np.float32
        )
    if kind == "inverted":
        monkeypatch.setattr(
            utils, "get_libero_image", lambda obs: obs["agentview_image"][::-1]
        )
    if kind != "valid":
        with pytest.raises((ValueError, RuntimeError)):
            utils.resize_policy_pair(raw, verify=True)
        return
    compact = utils.resize_policy_pair(raw, verify=True)
    for key, extract in zip(
        raw, (get_libero_image, get_libero_wrist_image), strict=True
    ):
        np.testing.assert_array_equal(raw[key], before[key])
        expected = resize_with_pad(
            np.ascontiguousarray(before[key][::-1, ::-1]), 224, 224
        )
        np.testing.assert_array_equal(extract(compact), expected)
        assert compact[key].flags.c_contiguous
        assert not np.shares_memory(raw[key], compact[key])


def test_libero_policy_resize_reset_and_chunk():
    from openpi_client.image_tools import resize_with_pad

    from rlinf.envs.sim.libero.libero_env import LiberoEnv
    from rlinf.envs.sim.libero.utils import resize_policy_pair

    env = LiberoEnv.__new__(LiberoEnv)
    env.is_libero_mem = False
    env.task_descriptions = ["a", "a"]
    env.resize_policy_images = True
    generator = np.random.default_rng(550)
    raw = {
        k: generator.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        for k in ("agentview_image", "robot0_eye_in_hand_image")
    }
    raw.update(
        robot0_eef_pos=np.zeros(3),
        robot0_eef_quat=np.array([0.0, 0.0, 0.0, 1.0]),
        robot0_gripper_qpos=np.zeros(2),
    )
    compact = resize_policy_pair(raw)
    wrapped = env._wrap_obs([raw, compact])
    for k, fn in (
        ("main_images", get_libero_image),
        ("wrist_images", get_libero_wrist_image),
    ):
        expected = resize_with_pad(np.ascontiguousarray(fn(raw)), 224, 224)
        np.testing.assert_array_equal(
            wrapped[k].numpy(), np.stack([expected, expected])
        )
    torch.testing.assert_close(
        wrapped["states"][0], wrapped["states"][1], rtol=0, atol=0
    )
    compact["robot0_eye_in_hand_image"] = raw["robot0_eye_in_hand_image"]
    with pytest.raises(ValueError):
        env._wrap_obs([compact])
