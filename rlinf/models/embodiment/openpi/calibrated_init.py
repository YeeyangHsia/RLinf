# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Construct a verified Pi0 backbone on meta only when all its weights come from SFT."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import random
from pathlib import Path

import numpy as np
import torch

from rlinf.utils.logging import get_logger

PINS = {
    42: "a8b9348a623c959855bcc3da059603a94ba013b88413f0059c85c1c6f468e915",
    43: "87451342d6321a4a3fd29ce7b3659d2fa5c5e55dfd6a218834044d41549dec14",
    44: "13b92916a54762e21906af95fbded0cc1441ba296fa8b22eff4d37884bc35f97",
    45: "b5512ee75ddc804bb64870e43580b95d61fe4e70b0fdf6d2d2ca54771562873b",
}
SOURCE = (
    (Path(os.environ["RL_MODEL"]) / "model.safetensors").resolve()
    if os.environ.get("RL_MODEL")
    else None
)
FILE_ID = (147333286, 7473091464, 1796985780772599860)


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _ident(value):
    return _digest(json.dumps(value, sort_keys=True, default=str).encode())


def _state():
    return _digest(torch.get_rng_state().numpy().tobytes())


def _others():
    np_state = np.random.get_state()
    return random.getstate(), np_state[1].tobytes(), np_state[2:]


def _signature(model):
    return _ident(
        [
            (k, list(t.shape), str(t.dtype), list(t.stride()), t.requires_grad)
            for k, t in model.named_parameters()
        ]
    )


def _file_id(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _load(seed):
    path = Path(__file__).parent / "init_calibration" / f"seed-{seed}.json"
    raw = path.read_bytes()
    if _digest(raw) != PINS[seed]:
        raise RuntimeError("Pi0 calibration file changed")
    r = json.loads(raw)
    if (
        r["seed"] != seed
        or r["device"] != "cpu"
        or len(r["extra"]) != 8
        or r["layers"] != 667
        or r["tensors"] != 675
        or not all(
            r[k] is True
            for k in ("torch_rng", "numpy_rng", "python_rng", "finite", "bitwise")
        )
    ):
        raise RuntimeError("Invalid Pi0 calibration record")
    return r


class CalibratedInit:
    """One construction only, bound to the checked file and CPU generator state."""

    def __init__(self, record):
        self.record = record
        self.names = None
        self.loaded = False

    @classmethod
    def select(cls, path, full, rl_cfg):
        if (
            full is not None
            or path is None
            or Path(path).resolve() != SOURCE
            or _file_id(SOURCE) != FILE_ID
            or not rl_cfg.add_value_head
            or not rl_cfg.train_expert_only
            or rl_cfg.is_nft
            or rl_cfg.config_name != "pi05_libero"
            or rl_cfg.rl_mode != "default"
            or torch.get_default_dtype() != torch.float32
            or torch.initial_seed() not in PINS
        ):
            return None
        record = _load(torch.initial_seed())
        if (
            record["arch"] != platform.machine()
            or record["torch_version"] != str(torch.__version__)
            or record["python"] != platform.python_version()
            or record["entry_sha"] != _state()
        ):
            return None
        return cls(record)

    def build(self, model, init, *args, **kw):
        r = self.record
        if (
            self.names is not None
            or r["entry_sha"] != _state()
            or _ident([args, kw]) != r["config"]
        ):
            raise ValueError(
                "Pi0 initialization input or RNG differs from the reference"
            )
        other = _others()
        with torch.device("meta"):
            init(*args, **kw)
        if not all(p.device.type == "meta" for p in model.parameters()) or list(
            model.named_buffers()
        ):
            raise RuntimeError("Unexpected device or buffers in Pi0 backbone")
        model.to_empty(device="cpu")
        self.names = set(model.state_dict())
        if (
            _signature(model) != r["shapes"]
            or len(self.names) != r["layers"]
            or self.names.intersection(r["extra"])
            or _others() != other
            or _state() != r["entry_sha"]
        ):
            raise RuntimeError("Pi0 backbone assembly differs from the calibrated path")
        state_bytes = base64.b64decode(r["after_backbone"], validate=True)
        if len(state_bytes) != torch.get_rng_state().numel():
            raise ValueError("CPU generator format changed")
        torch.set_rng_state(
            torch.from_numpy(np.frombuffer(state_bytes, dtype=np.uint8).copy())
        )

    def check_loaded(self, model, missing, unexpected):
        if (
            not self.names
            or unexpected
            or set(missing) != set(self.record["extra"])
            or self.names.intersection(missing)
            or set(model.state_dict()) != self.names.union(missing)
        ):
            raise RuntimeError("The SFT did not fully populate the empty Pi0 backbone")
        self.loaded = True

    def finish(self, model):
        r = self.record
        if not self.loaded or _file_id(SOURCE) != FILE_ID or _state() != r["end_sha"]:
            raise RuntimeError("Pi0 load or final CPU RNG check failed")
        items = model.state_dict()
        if (
            len(items) != r["tensors"]
            or sum(t.numel() for t in items.values()) != r["elements"]
            or sum(t.nbytes for t in items.values()) != r["bytes"]
            or not all(t.device.type == "cpu" for t in items.values())
        ):
            raise RuntimeError("Pi0 tensor geometry or placement differs after loading")
        actual = {
            k: _digest(items[k].contiguous().view(torch.uint8).numpy().tobytes())
            for k in r["extra"]
        }
        if actual != r["extra"]:
            raise RuntimeError("Value head differs from the original initialization")
        get_logger().info(
            "Pi0 init verified seed=%d layers=%d tensors=%d entry=%s end=%s head=%s record=%s",
            r["seed"],
            len(self.names),
            len(items),
            r["entry_sha"],
            r["end_sha"],
            _ident(actual),
            PINS[r["seed"]],
        )
