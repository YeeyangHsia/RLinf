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

from omegaconf import OmegaConf

from rlinf.runners.sft_runner import SFTRunner


class _Handle:
    def __init__(self, value=None):
        self._value = value

    def wait(self):
        return self._value

    def consume_duration(self):
        return 0.0


class _RecordingActor:
    def __init__(self):
        self.events = []

    def get_max_steps_per_epoch(self):
        return _Handle([100])

    def set_global_step(self, step):
        self.events.append(("step", step))

    def start_profile(self, step):
        self.events.append(("start", step))
        return _Handle()

    def stop_profile(self):
        self.events.append(("stop", None))
        return _Handle()

    def run_training(self):
        self.events.append(("train", None))
        return _Handle([{"loss": 1.0}])


def _make_runner(tmp_path, profiling, max_steps):
    cfg = {
        "runner": {
            "logger": {
                "log_path": str(tmp_path),
                "experiment_name": "sft",
                "logger_backends": [],
            },
            "max_steps": max_steps,
            "val_check_interval": 0,
            "save_interval": -1,
        },
        "cluster": {"profiling": profiling} if profiling is not None else {},
    }
    actor = _RecordingActor()
    return SFTRunner(OmegaConf.create(cfg), actor), actor


def test_sft_runner_profiles_only_configured_steps(tmp_path):
    runner, actor = _make_runner(
        tmp_path,
        {"backend": "msprof", "worker_groups": ["ActorGroup"], "steps": [1]},
        max_steps=3,
    )

    runner.run()

    assert actor.events == [
        ("step", 0),
        ("train", None),
        ("step", 1),
        ("start", 1),
        ("train", None),
        ("stop", None),
        ("step", 2),
        ("train", None),
    ]


def test_sft_runner_profiles_every_step_without_steps(tmp_path):
    runner, actor = _make_runner(
        tmp_path,
        {"backend": "msprof", "worker_groups": ["ActorGroup"]},
        max_steps=2,
    )

    runner.run()

    assert actor.events == [
        ("step", 0),
        ("start", 0),
        ("train", None),
        ("stop", None),
        ("step", 1),
        ("start", 1),
        ("train", None),
        ("stop", None),
    ]


def test_sft_runner_profiles_by_global_step_after_resume(tmp_path):
    runner, actor = _make_runner(
        tmp_path,
        {"backend": "msprof", "worker_groups": ["ActorGroup"], "steps": [6]},
        max_steps=7,
    )
    runner.global_step = 5

    runner.run()

    assert actor.events == [
        ("step", 5),
        ("train", None),
        ("step", 6),
        ("start", 6),
        ("train", None),
        ("stop", None),
    ]


def test_sft_runner_skips_profiling_when_disabled(tmp_path):
    runner, actor = _make_runner(
        tmp_path,
        {"backend": "msprof", "enabled": False, "steps": [0]},
        max_steps=2,
    )

    runner.run()

    assert actor.events == [
        ("step", 0),
        ("train", None),
        ("step", 1),
        ("train", None),
    ]


def test_sft_runner_without_profiling_config_does_not_profile(tmp_path):
    runner, actor = _make_runner(tmp_path, None, max_steps=1)

    runner.run()

    assert actor.events == [("step", 0), ("train", None)]
