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

"""Per-step frozen SigLIP token exchange for synchronous, collocated PPO."""

import atexit
import json
import os
from pathlib import Path

import torch

from rlinf.models.embodiment.openpi.modules.model import IMAGE_KEYS
from rlinf.models.embodiment.openpi.prefix_ipc import AscendIPC
from rlinf.utils.logging import get_logger


def _write(path: Path, data: dict) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data))
    pending.replace(path)


class RolloutPrefixCache:
    """Keep live trajectory chunks until the colocated reader has copied every row."""

    def __init__(
        self,
        scope: str,
        depth: int,
        heads: int,
        dim: int,
        dtype: torch.dtype,
        *,
        capacity: int = 8 << 30,
        paired: bool = False,
    ):
        self.folder = Path(scope)
        if not self.folder.is_dir() or self.folder.stat().st_mode & 0o077:
            raise ValueError("Prefix IPC requires a private run directory")
        self.layers, self.heads, self.dim = depth * 2, heads, dim
        self.dtype = dtype
        self.capacity = capacity
        self.paired = paired
        self.resident = 0
        self.regions = {}
        self.imports = {}
        self.exports = 0
        self.enabled = True
        torch.npu.current_stream()
        self.device, self.pid = AscendIPC().identity()
        self.reader = self.folder / f"actor-{self.device}"
        role = os.environ["WORKER_NAME"].split(":")[0]
        if role == "ActorGroup":
            _write(self.reader, {"pid": self.pid})
        get_logger().info("Prefix IPC ready role=%s card=%d", role, self.device)
        atexit.register(self.close)

    def close(self) -> None:
        """Close mappings. Never free storage while a reader can still be using it."""
        for region, _, _ in self.imports.values():
            region.close()
        self.imports.clear()
        self._retire()

    def _retire(self) -> None:
        for path, region in list(self.regions.items()):
            done = path.with_suffix(".done")
            if done.exists():
                size = region.size
                region.close()
                self.resident -= size
                del self.regions[path]
                done.unlink()
                path.unlink(missing_ok=True)

    def _slot(self, step: int, chunk: int) -> Path:
        return self.folder / f"gpu{self.device}-step{step}-chunk{chunk}"

    def _prepare_slot(self, step: int, chunk: int, size: int) -> None:
        if not self.paired:
            self._retire()
            return
        # Leave both steps resident until the full window is acknowledged.
        # A reader may still be gathering step n while step n+1 is exported.
        if (
            step < 0
            or chunk not in range(16)
            or self.exports != (step * 16 + chunk) * 32
            or size != 1 << 26
            or self.capacity != 2 << 30
        ):
            raise RuntimeError("Out-of-order paired vision export")
        slot = (step % 2) * 16 + chunk
        if slot == 0:
            if any(not p.with_suffix(".done").exists() for p in self.regions):
                raise RuntimeError("Unacknowledged previous vision window")
            self._retire()
        if len(self.regions) != slot or self.resident != slot * size:
            raise RuntimeError("Incomplete paired vision window")

    def publish(self, kv: tuple, sources: list, prompt=None) -> torch.Tensor:
        """Export only the actual policy output. Bootstrap-only calls have no slot."""
        (source,) = sources
        key = source.key
        step, chunk = key.step_id, key.chunk_id
        batch, length, heads, dim = kv[0][0].shape
        if key.epoch_id or key.stage_id or batch != source.size or source.offset:
            raise ValueError(
                "Prefix IPC expects one complete synchronous source per rank"
            )
        if (heads, dim) != (self.heads, self.dim) or kv[0][0].dtype != self.dtype:
            raise ValueError("Unexpected KV shape or dtype")
        path = self._slot(step, chunk)
        self._prepare_slot(step, chunk, kv[0][0].nbytes * self.layers)
        if path in self.regions or path.exists():
            raise RuntimeError("Duplicate live IPC chunk")
        size = kv[0][0].nbytes * self.layers
        if self.resident + size > self.capacity:
            get_logger().warning("Prefix IPC budget exhausted; preserving live chunks")
            return torch.full((batch, 5), -1, dtype=torch.int64)
        consumer = json.loads(self.reader.read_text())["pid"]
        packed = torch.stack([x for pair in kv for x in pair], dim=1).contiguous()
        stream = torch.npu.current_stream()
        stream.synchronize()
        region = AscendIPC()
        token = region.allocate(size, consumer)
        try:
            region.copy(packed.data_ptr(), 0, size, stream.npu_stream)
            stream.synchronize()
            _write(
                path,
                {
                    "token": token.hex(),
                    "size": size,
                    "batch": batch,
                    "length": length,
                    "consumer": consumer,
                    "prompt": prompt,
                },
            )
        except Exception:
            region.close()
            raise
        self.regions[path] = region
        self.resident += size
        self.exports += batch
        get_logger().info(
            "Vision export pid=%d step=%d chunk=%d card=%d batch=%d width=%d bytes=%d live=%d",
            os.getpid(),
            step,
            chunk,
            self.device,
            batch,
            length,
            size,
            self.resident,
        )
        return torch.tensor(
            [[self.device, step, chunk, i, length] for i in range(batch)],
            dtype=torch.int64,
        )

    def _import(self, path: Path, width: int, row_bytes: int) -> tuple:
        if path not in self.imports:
            metadata = json.loads(path.read_text())
            count = metadata["batch"]
            if (
                metadata["consumer"] != self.pid
                or metadata["size"] != row_bytes * count
                or metadata["length"] != width
            ):
                raise RuntimeError("Incorrect consumer or IPC geometry")
            region = AscendIPC()
            region.attach(bytes.fromhex(metadata["token"]), metadata["size"])
            self.imports[path] = (region, count, set())
        return self.imports[path]

    def fetch(self, refs: torch.Tensor, mask: torch.Tensor) -> tuple | None:
        """Gather shuffled samples directly into a private NPU micro-batch."""
        if not self.enabled:
            return None
        rows = refs.cpu().tolist()
        width = rows[0][-1]
        if (
            width <= 0
            or width > mask.shape[1]
            or any(
                r[0] != self.device or r[-1] != width or r[1] != rows[0][1]
                for r in rows
            )
        ):
            get_logger().warning("Prefix IPC miss: incompatible routes or lengths")
            return None
        output = torch.empty(
            (len(rows), self.layers, width, self.heads, self.dim),
            device=mask.device,
            dtype=self.dtype,
        )
        stride = output.nbytes // len(rows)
        transfers = []
        for _, step, chunk, index, _ in rows:
            path = self._slot(step, chunk)
            if not path.exists() or path.with_suffix(".done").exists():
                get_logger().warning(
                    "Prefix IPC miss: absent or completed slot %s", path.name
                )
                return None
            region, count, consumed = self._import(path, width, stride)
            if not 0 <= index < count or index in consumed:
                raise RuntimeError("Out-of-range or duplicate cache row")
            transfers.append((region, index, path))
        stream = torch.npu.current_stream()
        stream.synchronize()
        try:
            for dest, (region, index, _) in enumerate(transfers):
                region.copy(
                    output.data_ptr() + dest * stride,
                    index * stride,
                    stride,
                    stream.npu_stream,
                )
        finally:
            stream.synchronize()
        for region, index, path in transfers:
            _, count, consumed = self.imports[path]
            consumed.add(index)
            if len(consumed) == count:
                region.close()
                del self.imports[path]
                path.with_suffix(".done").touch()
        columns = output.transpose(0, 1).contiguous().unbind(0)
        return mask[:, :width].contiguous(), tuple(
            zip(columns[::2], columns[1::2], strict=True)
        )


class VisionExchange:
    """Share only frozen camera tokens. Language and all KV are recomputed by the actor."""

    def __init__(self, transport):
        self.transport = transport
        self.enabled = True
        self.step = -1
        self.consumed = set()
        self.prefill = None

    @staticmethod
    def eligible(model, obs):
        if (
            model.img.training
            or not model.rl_cfg.train_expert_only
            or model._config.short_memory
            or model._config.pytorch_numerics
            or any(p.requires_grad for p in model.img.parameters())
            or set(obs.images) != set(IMAGE_KEYS)
            or set(obs.image_masks) != set(IMAGE_KEYS)
        ):
            return False
        if not all(obs.images[k].shape == (32, 224, 224, 3) for k in IMAGE_KEYS):
            return False
        masks = torch.stack([obs.image_masks[k].reshape(-1).bool() for k in IMAGE_KEYS])
        return masks.shape == (3, 32) and bool(masks[:2].all() & ~masks[2].any())

    @staticmethod
    def valid_pair(tokens):
        return len(tokens) == 2 and all(
            x.dtype == torch.bfloat16
            and x.shape == (32, 256, 2048)
            and not x.requires_grad
            for x in tokens
        )

    @staticmethod
    def same(a, b):
        return (
            a.shape == b.shape
            and a.dtype == b.dtype == torch.bfloat16
            and bool(torch.isfinite(a).all())
            and torch.equal(
                a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
            )
        )

    def publish(self, features, sources, obs=None):
        if (
            len(sources) != 1
            or sources[0].size != 32
            or sources[0].offset
            or sources[0].key.epoch_id
            or sources[0].key.stage_id
            or sources[0].key.chunk_id not in range(16)
        ):
            raise ValueError("Vision exchange expects one complete policy batch")
        if not self.enabled or not features:
            return torch.full((32, 5), -1, dtype=torch.long)
        tokens = [features[k] for k in IMAGE_KEYS[:2]]
        if len(features) != 2 or not self.valid_pair(tokens):
            raise ValueError("Invalid SigLIP feature geometry")
        pair = tuple(x.unsqueeze(2) for x in tokens)
        if self.prefill is not None:
            from rlinf.models.embodiment.openpi.lane_prefill import prompt_record

            return self.transport.publish((pair,), sources, prompt_record(obs))
        return self.transport.publish((pair,), sources)

    def routes(self, refs, step):
        if refs.dtype != torch.int64 or refs.shape != (32, 5):
            raise ValueError("Invalid feature references")
        ids = []
        for card, source_step, chunk, row, width in refs.cpu().tolist():
            if (
                card != self.transport.device
                or source_step != step
                or width != 256
                or chunk not in range(16)
                or row not in range(32)
            ):
                raise ValueError("Stale or misrouted vision features")
            ids.append(chunk * 32 + row)
        if len(set(ids)) != 32 or step < self.step:
            raise ValueError("Duplicate or stale batch")
        if step == self.step:
            if self.consumed.intersection(ids):
                raise ValueError("Repeated feature row")
        elif step != self.step + 1 or (self.step >= 0 and len(self.consumed) != 512):
            raise ValueError("Incomplete vision epoch")
        return ids

    def fetch(self, model, obs, refs):
        if not self.enabled:
            return None
        step = model.global_step
        try:
            if not self.eligible(model, obs):
                raise ValueError("Vision tower or masks changed")
            ids = self.routes(refs, step)
            if self.prefill is not None:
                tokens = self.prefill.tokens(obs, step, ids)
            else:
                mask = torch.ones((32, 256), device=obs.state.device, dtype=torch.bool)
                _, pairs = self.transport.fetch(refs, mask)
                tokens = [x.squeeze(2) for x in pairs[0]]
            if not self.valid_pair(tokens):
                raise ValueError("Invalid fetched features")
            check = self.step != step
            if check:
                for k, token in zip(IMAGE_KEYS[:2], tokens, strict=True):
                    ref = model.img(obs.images[k])[0]
                    if not self.same(ref, token):
                        raise ValueError("Non-finite or unequal SigLIP tokens")
                self.step = step
                self.consumed.clear()
            self.consumed.update(ids)
            get_logger().info(
                "Vision consumed step=%d card=%d checked=%s count=%d ids=%s",
                step,
                self.transport.device,
                check,
                len(self.consumed),
                ",".join(map(str, ids)),
            )
            return dict(zip(IMAGE_KEYS[:2], tokens, strict=True))
        except Exception:
            self.enabled = False
            get_logger().exception("Vision rejected step=%d", step)
            return None
