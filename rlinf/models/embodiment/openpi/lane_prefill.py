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

"""Prepare frozen Gemma rows in their exact future Actor batch positions."""

import json
import time
from types import SimpleNamespace

import torch

from rlinf.models.embodiment.openpi.modules.model import IMAGE_KEYS
from rlinf.utils.logging import get_logger


def make_plan(seed, rank):
    """Sort only along the microbatch axis. Never move a row across columns."""
    if rank not in range(4) or seed != 42:
        raise ValueError("Unexpected prefill rank or seed")
    order = torch.randperm(
        512, generator=torch.Generator().manual_seed(seed + rank)
    ).reshape(16, 32)
    sources, batches = order.sort(dim=0)
    return order, sources, batches * 32 + torch.arange(32)


def prompt_record(obs):
    ids, mask = obs.tokenized_prompt, obs.tokenized_prompt_mask
    if (
        ids.shape != mask.shape
        or len(ids.shape) != 2
        or ids.shape[0] != 32
        or ids.shape[1] not in (20, 21)
        or ids.dtype not in (torch.int32, torch.int64)
        or mask.dtype != torch.bool
    ):
        raise RuntimeError("Incompatible prefill text")
    return {
        "ids": ids.tolist(),
        "mask": mask.tolist(),
        "int32": ids.dtype == torch.int32,
    }


def _flat(cache):
    out, mask, kv = cache
    if len(kv) != 18 or any(len(pair) != 2 for pair in kv):
        raise RuntimeError("Expected all 18 Gemma layers")
    return (out, mask, *(t for pair in kv for t in pair))


def _same(x, y):
    return (
        x.dtype == y.dtype
        and x.shape == y.shape
        and bool(x.isfinite().all())
        and torch.equal(
            x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
        )
    )


class LanePrefill:
    def __init__(self, exchange):
        self.exchange = exchange
        self.step = -1
        self.data = []
        self.used = 0

    def _read(self, step, chunk):
        transport = self.exchange.transport
        path = transport._slot(step, chunk)
        deadline = time.monotonic() + 90
        while not path.exists():
            if time.monotonic() > deadline:
                raise TimeoutError(f"Missing vision slot {step}/{chunk}")
            time.sleep(0.003)
        raw = json.loads(path.read_text())
        text = raw["prompt"]
        if (
            raw["consumer"] != transport.pid
            or len(text["ids"]) != 32
            or len(text["mask"]) != 32
        ):
            raise RuntimeError("Invalid prompt metadata")
        return text

    @torch.no_grad()
    def prepare(self, model, seed, rank, step):
        if (
            step != self.step + 1
            or self.data
            or step != model.global_step
            or not model.rl_cfg.train_expert_only
            or model.pcd
            or self.exchange.transport.device != 4 + rank
            or not self.exchange.enabled
            or not self.exchange.transport.paired
        ):
            raise RuntimeError("Invalid actor prefill state")
        self.step, self.used = step, 0
        self.order, sources, targets = make_plan(seed, rank)
        transport = self.exchange.transport
        dev = model.device
        meta = {}
        meta[0] = self._read(step, 0)
        begin = time.monotonic()
        active = 0.0
        started = None
        for i, (row, dest) in enumerate(zip(sources.tolist(), targets, strict=True)):
            for chunk in sorted({x // 32 for x in row}):
                if chunk not in meta:
                    meta[chunk] = self._read(step, chunk)
            now = time.monotonic()
            if started is None:
                started = now
            refs = torch.tensor(
                [[transport.device, step, x // 32, x % 32, 256] for x in row],
                dtype=torch.long,
            )
            mask = torch.ones((32, 256), device=dev, dtype=torch.bool)
            _, pairs = transport.fetch(refs, mask)
            tokens = [x.squeeze(2) for x in pairs[0]]
            if not self.exchange.valid_pair(tokens):
                raise RuntimeError("Unexpected prefetched image geometry")
            ids = torch.tensor(
                [meta[x // 32]["ids"][x % 32] for x in row],
                device=dev,
                dtype=torch.int32 if meta[0]["int32"] else torch.long,
            )
            prompt_mask = torch.tensor(
                [meta[x // 32]["mask"][x % 32] for x in row],
                device=dev,
                dtype=torch.bool,
            )
            masks = {
                k: torch.ones(32, device=dev, dtype=torch.bool) for k in IMAGE_KEYS[:2]
            }
            obs = SimpleNamespace(
                images=dict.fromkeys(IMAGE_KEYS[:2]),
                image_masks=masks,
                tokenized_prompt=ids,
                tokenized_prompt_mask=prompt_mask,
            )
            vision = dict(zip(IMAGE_KEYS[:2], tokens, strict=True))
            prefix = model.build_prefix_cache(obs, vision=vision)
            item = (*tokens, ids, prompt_mask, *_flat(prefix))
            if not self.data:
                self.data = [
                    torch.empty((512, *t.shape[1:]), dtype=t.dtype, device=dev)
                    for t in item
                ]
            index = dest.to(dev)
            for buf, t in zip(self.data, item, strict=True):
                if (
                    buf.shape[1:] != t.shape[1:]
                    or buf.dtype != t.dtype
                    or t.requires_grad
                ):
                    raise RuntimeError("Prefill geometry changed within one rollout")
                buf.index_copy_(0, index, t)
            torch.npu.current_stream().synchronize()
            active += time.monotonic() - now
        if len(meta) != 16 or transport.imports:
            raise RuntimeError("Incomplete prefill reads")
        get_logger().info(
            "Lane prepared step=%d rank=%d width=%d rows=512 start=%.6f ready=%.6f active=%.6f bytes=%d",
            step,
            rank,
            self.data[4].shape[1],
            started - begin,
            time.monotonic() - begin,
            active,
            sum(t.nbytes for t in self.data),
        )

    def _slice(self, start):
        return [t[start : start + 32] for t in self.data]

    def tokens(self, obs, step, ids):
        if (
            not self.data
            or step != self.step
            or self.used >= 512
            or ids != self.order[self.used // 32].tolist()
        ):
            raise RuntimeError("Actor permutation changed")
        a, b, words, mask = self._slice(self.used)[:4]
        if not _same(words, obs.tokenized_prompt) or not _same(
            mask, obs.tokenized_prompt_mask
        ):
            raise RuntimeError("Actor text differs from the prefetched input")
        return a, b

    def take(self, model, obs, vision):
        if model.global_step != self.step or not self.data:
            raise RuntimeError("Missing lane prefill")
        out, mask, *cache = self._slice(self.used)[4:]
        kv = tuple(zip(cache[::2], cache[1::2], strict=True))
        ready = out, mask, kv
        checked = self.used == 0
        if checked:
            ref = model.build_prefix_cache(obs, vision=vision)
            if not all(
                _same(x, y) for x, y in zip(_flat(ready), _flat(ref), strict=True)
            ):
                raise RuntimeError("Prefill differs from Actor Gemma")
        self.used += 32
        get_logger().info(
            "Lane consumed step=%d card=%d rows=%d verified=%s",
            self.step,
            self.exchange.transport.device,
            self.used,
            checked,
        )
        if self.used == 512:
            self.data.clear()
        return ready
