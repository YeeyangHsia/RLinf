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

from __future__ import annotations

import functools
import importlib.util

import torch
import torch.nn.functional as F

from rlinf.scheduler import AcceleratorType, Worker


@functools.cache
def inductor_available() -> bool:
    """Return whether ``triton`` can be imported for TorchInductor compilation.

    Used as the process-wide default for :func:`set_torch_compile`; an explicit
    ``torch_compile`` setting in model configuration overrides this default.
    """
    return importlib.util.find_spec("triton") is not None


# Kernels stay compiled wherever Inductor works, unless a caller turns this off
# before the first forward.
_torch_compile_enabled = inductor_available()
_sdpa_attention_enabled: bool | None = None


def set_torch_compile(enabled: bool) -> None:
    """Enable or disable OpenPI fused-kernel compilation for this process."""
    global _torch_compile_enabled
    _torch_compile_enabled = bool(enabled)


def torch_compile_enabled() -> bool:
    return _torch_compile_enabled


def set_sdpa_attention(enabled: bool | None) -> None:
    """Enable, disable, or reset OpenPI fused SDPA attention for this process."""
    global _sdpa_attention_enabled
    _sdpa_attention_enabled = enabled if enabled is None else bool(enabled)


def sdpa_attention_enabled() -> bool:
    """Whether OpenPI Gemma attention dispatches to fused SDPA.

    Defaults to the active accelerator via ``Worker.accelerator_type`` so
    rollout and training use the same attention backend on each platform.
    """
    if _sdpa_attention_enabled is not None:
        return _sdpa_attention_enabled
    return Worker.accelerator_type == AcceleratorType.NPU


def _npu_rope_enabled(x: torch.Tensor) -> bool:
    """Whether ``x`` can take the fused ``npu_rotary_mul`` kernel.

    The kernel reads BSND on the NPU with batch and head counts below 1000 and
    a head dimension below 896 that is a multiple of two.
    """
    return (
        x.device.type == "npu"
        and x.dim() == 4
        and x.shape[0] < 1000
        and x.shape[2] < 1000
        and x.shape[-1] < 896
        and x.shape[-1] % 2 == 0
    )


def _npu_rms_norm_enabled(x: torch.Tensor) -> bool:
    """Whether ``x`` can take the fused ``npu_rms_norm`` kernel."""
    return x.device.type == "npu" and 1 <= x.dim() <= 8


def rms_norm(
    x: torch.Tensor,
    gamma: torch.Tensor | None,
    *,
    eps: float = 1e-6,
    fused: bool = True,
) -> torch.Tensor:
    """RMS-normalize ``x`` in FP32 with optional per-channel ``gamma``.

    On NPU the normalization runs in one ``npu_rms_norm`` kernel. Adaptive
    callers pass ``None`` to normalize without affine scaling. Callers that
    need the reference numerics can pass ``fused=False``.
    """
    x_float = x.float()
    if fused and _npu_rms_norm_enabled(x_float):
        import torch_npu

        if gamma is None:
            gamma = torch.ones(
                x_float.shape[-1], dtype=torch.float32, device=x_float.device
            )
        else:
            gamma = gamma.float()
        return torch_npu.npu_rms_norm(x_float, gamma, epsilon=eps)[0]
    normed = x_float * torch.rsqrt(torch.mean(x_float**2, dim=-1, keepdim=True) + eps)
    if gamma is None:
        return normed
    return normed * gamma.float()


def apply_rope_half(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    full_cos: torch.Tensor | None = None,
    full_sin: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rotate ``x`` by half-layout RoPE from ``(..., D/2)`` cos/sin tables.

    On NPU a single ``npu_rotary_mul`` kernel replaces the chunk, multiply and
    concat sequence. Rotating in FP32 keeps the eager rounding. Callers that
    rotate a query/key pair pass the pre-doubled tables through ``full_cos``
    and ``full_sin`` so the pair shares one concat.
    """
    if _npu_rope_enabled(x):
        import torch_npu

        if full_cos is None:
            full_cos = torch.cat((cos, cos), dim=-1)
        if full_sin is None:
            full_sin = torch.cat((sin, sin), dim=-1)
        return torch_npu.npu_rotary_mul(
            x.float(), full_cos, full_sin, rotary_mode="half"
        ).to(x.dtype)
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)


def apply_rope_half_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate a query/key pair with shared doubled RoPE tables on NPU."""
    if _npu_rope_enabled(q) and _npu_rope_enabled(k):
        full_cos = torch.cat((cos, cos), dim=-1)
        full_sin = torch.cat((sin, sin), dim=-1)
    else:
        full_cos = None
        full_sin = None
    return (
        apply_rope_half(q, cos, sin, full_cos=full_cos, full_sin=full_sin),
        apply_rope_half(k, cos, sin, full_cos=full_cos, full_sin=full_sin),
    )


def _gelu_glu_eager(
    gate_input: torch.Tensor, value_input: torch.Tensor
) -> torch.Tensor:
    return F.gelu(gate_input, approximate="tanh") * value_input


_gelu_glu_compiled = torch.compile(_gelu_glu_eager)


def gelu_glu(gate_input: torch.Tensor, value_input: torch.Tensor) -> torch.Tensor:
    """Fused GELU-GLU activation: ``gelu(gate_input) * value_input``."""
    fn = _gelu_glu_compiled if _torch_compile_enabled else _gelu_glu_eager
    return fn(gate_input, value_input)


def _str_to_dtype(dtype_str: str) -> torch.dtype:
    """Convert string dtype to torch dtype."""
    mapping = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "mp_bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    return mapping[dtype_str]
