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

# Override of Ray's NPUAcceleratorManager
# https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/npu.py

import logging
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Optional, Union

from ray._private.accelerators.npu import NPUAcceleratorManager

from .accelerator import AcceleratorManager, AcceleratorType, ProfileConfig

logger = logging.getLogger(__name__)

# Env vars that hand the per-worker profiler settings from `Cluster.allocate`
# to the worker process. They are only set on workers selected by
# `cluster.profiling.worker_groups`.
NPU_PROFILE_ENABLED_ENV = "RLINF_NPU_PROFILE_ENABLED"
NPU_PROFILE_OUT_DIR_ENV = "RLINF_NPU_PROFILE_OUT_DIR"
NPU_PROFILE_NAME_ENV = "RLINF_NPU_PROFILE_NAME"
NPU_PROFILE_LEVEL_ENV = "RLINF_NPU_PROFILE_LEVEL"
NPU_PROFILE_L2_ENV = "RLINF_NPU_PROFILE_L2"
NPU_PROFILE_WITH_STACK_ENV = "RLINF_NPU_PROFILE_WITH_STACK"
NPU_PROFILE_WITH_MODULES_ENV = "RLINF_NPU_PROFILE_WITH_MODULES"
NPU_PROFILE_RECORD_SHAPES_ENV = "RLINF_NPU_PROFILE_RECORD_SHAPES"
NPU_PROFILE_MEMORY_ENV = "RLINF_NPU_PROFILE_MEMORY"

# The open torch_npu profiler of this worker process, owned by the profiling
# window the runner opens and closes around one training step.
_npu_step_profiler = None

# CANN accepts only these characters in a profiling output path. The run log
# directory contains ':' from its timestamp, so the derived default path needs
# normalization before it reaches the exporter.
_UNSAFE_PATH_CHARS = re.compile(r"[^./_\-\s~0-9a-zA-Z]")

if TYPE_CHECKING:
    from ...collective import CollectiveGroupOptions


@AcceleratorManager.register_profiling_config(AcceleratorType.NPU)
@dataclass
class AscendNPUProfileConfig(ProfileConfig):
    """Ascend NPU profiling with the in-process torch_npu profiler.

    Unlike the command-wrapping backends, collection runs inside each worker:
    the runner opens a window with ``start_profile`` and closes it with
    ``stop_profile``, and every profiled worker exports one
    MindStudio-Insight-importable ``*_ascend_pt`` tree under ``output_dir``.
    """

    BACKEND_TYPE: ClassVar[str] = "msprof"

    backend: str = "msprof"
    """Profiling backend identifier — always ``"msprof"`` for this class."""

    level: Union[int, str] = "1"
    """CANN profiler level: ``none``, ``0``, ``1`` or ``2``.

    ``1`` adds AI Core pipeline utilization through ``PipeUtilization``; ``2``
    collects CANN's fuller metric set. Higher levels cost more wall time and
    disk.
    """

    l2_cache: bool = False
    """Collect L2 cache sampling; increases the profiler overhead."""

    with_stack: bool = False
    """Record Python call stacks of CPU-side operators.

    This is the setting that answers "which Python line issued this operator".
    It needs the Python-level stack unwinding and can dominate the export size.
    """

    with_modules: bool = False
    """Record the module hierarchy of CPU-side operators."""

    record_shapes: bool = False
    """Record tensor shapes in operator events."""

    profile_memory: bool = False
    """Record NPU memory allocation and release events."""

    def __post_init__(self):
        """Normalize and validate the CANN profiler level and output path."""
        super().__post_init__()
        self.level = str(self.level).strip().lower()
        assert self.level in ("none", "0", "1", "2"), (
            f"cluster.profiling.level must be one of none, 0, 1, 2, got {self.level!r}."
        )
        if self.output_dir is not None:
            output_dir = str(self.output_dir)
            safe_output_dir = _UNSAFE_PATH_CHARS.sub("-", output_dir)
            if safe_output_dir != output_dir:
                logger.warning(
                    "CANN rejects characters outside [A-Za-z0-9._~ /-] in the "
                    "profiling path; writing to %r instead of %r.",
                    safe_output_dir,
                    output_dir,
                )
                self.output_dir = safe_output_dir

    def check(self) -> bool:
        """Return whether this node has Ascend NPU devices to profile."""
        return NPUAcceleratorManager.get_current_node_num_accelerators() > 0


def boolean_attention_mask(attn_mask, _cache={}, *, use_cache: bool = True):
    """The boolean form of a {0, -inf} float mask, or None if it carries biases.

    Verifying the mask forces a device sync, and HF models pass one mask tensor
    through every layer, so the verdict is cached per live tensor identity.
    """
    import weakref

    import torch

    if (
        attn_mask is None
        or not attn_mask.dtype.is_floating_point
        or attn_mask.requires_grad
    ):
        return None
    use_cache = use_cache and not torch.is_inference(attn_mask)
    version = attn_mask._version if use_cache else None
    entry = _cache.get(id(attn_mask)) if use_cache else None
    if entry is not None:
        ref, cached_version, result = entry
        if ref() is attn_mask and cached_version == version:
            return result
    floor = torch.finfo(attn_mask.dtype).min * 0.5
    keep = attn_mask == 0
    # An entirely masked finite row still has a softmax distribution. A
    # boolean row instead yields zero, so only all-minus-inf rows may convert.
    safe_rows = keep.any(dim=-1) | torch.isneginf(attn_mask).all(dim=-1)
    convertible = (keep | (attn_mask <= floor)).all() & safe_rows.all()
    result = keep if bool(convertible) else None
    if use_cache:
        if len(_cache) >= 8:
            _cache.clear()
        key = id(attn_mask)
        ref = weakref.ref(
            attn_mask,
            lambda dead_ref, k=key: (
                _cache.pop(k, None) if _cache.get(k, (None,))[0] is dead_ref else None
            ),
        )
        _cache[key] = (ref, version, result)
    return result


def install_npu_sdpa_mask_cast() -> bool:
    """Cast {0, -inf} float SDPA masks to boolean so the NPU keeps its fused kernel.

    torch-npu decomposes SDPA into matmul-softmax for floating masks (4-13x
    slower); the additive causal masks HF models build are boolean in content.
    Masks carrying real biases are left untouched. Idempotent; returns whether
    the wrapper is installed.
    """
    import torch

    functional = torch.nn.functional
    if getattr(functional.scaled_dot_product_attention, "_rlinf_npu_mask_cast", False):
        return True
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return False

    original = functional.scaled_dot_product_attention

    def scaled_dot_product_attention(
        query, key, value, attn_mask=None, *args, **kwargs
    ):
        if attn_mask is not None and attn_mask.dtype.is_floating_point:
            capturing = getattr(torch.npu, "is_current_stream_capturing", None)
            # Evaluating boolean_attention_mask reads a device scalar on the
            # host, which is illegal during stream capture and cannot re-check
            # mask values copied into static buffers on replay.
            if capturing is None or not capturing():
                keep = boolean_attention_mask(attn_mask, use_cache=True)
                if keep is not None:
                    attn_mask = keep
        return original(query, key, value, attn_mask, *args, **kwargs)

    scaled_dot_product_attention._rlinf_npu_mask_cast = True
    functional.scaled_dot_product_attention = scaled_dot_product_attention
    logger.info("NPU SDPA float-mask cast installed (FlashAttentionScore path).")
    return True


def install_npu_fused_rotary() -> bool:
    """Serve HF Llama's rotary embedding from ``npu_rotary_mul`` (3x faster).

    Module-level, so every Llama-family model built afterwards picks it up.
    Idempotent; returns whether the patch is installed.
    """
    import torch

    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return False
    try:
        import torch_npu
        from transformers.models.llama import modeling_llama
    except ImportError:
        return False
    if getattr(modeling_llama.apply_rotary_pos_emb, "_rlinf_npu_fused", False):
        return True

    def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        return (
            torch_npu.npu_rotary_mul(q, cos, sin),
            torch_npu.npu_rotary_mul(k, cos, sin),
        )

    apply_rotary_pos_emb._rlinf_npu_fused = True
    modeling_llama.apply_rotary_pos_emb = apply_rotary_pos_emb
    logger.info("NPU fused rotary embedding installed for Llama models.")
    return True


@AcceleratorManager.register_manager(AcceleratorType.NPU)
class AscendNPUManager(AcceleratorManager):
    """Utility Class for Ascend NPU."""

    @staticmethod
    def get_num_devices():
        """Get the number of Ascend NPU devices on the node."""
        return NPUAcceleratorManager.get_current_node_num_accelerators()

    @staticmethod
    def get_accelerator_type():
        """Get the type of the accelerator."""
        return AcceleratorType.NPU

    @staticmethod
    def get_accelerator_model():
        """Get the model of the Ascend NPU."""
        return NPUAcceleratorManager.get_current_node_accelerator_type()

    @staticmethod
    def get_accelerator_env_var(visible_accelerators: list[str]) -> dict[str, str]:
        """Get the environment variables related to the accelerator.

        Args:
            visible_accelerators (List[str]): A list of visible accelerator IDs.

        Returns:
            Dict[str, str]: A dictionary containing the accelerator environment variables.
        """
        env_vars = {}
        visible_accelerators_str = ",".join(visible_accelerators)

        env_vars["ASCEND_RT_VISIBLE_DEVICES"] = visible_accelerators_str
        env_vars["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
        # https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/npu.py#L91

        return env_vars

    @staticmethod
    def get_visible_devices():
        """Get the visible device IDs."""
        visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", None)

        if visible_devices is None or visible_devices == "":
            return []
        else:
            try:
                visible_devices = [int(v.strip()) for v in visible_devices.split(",")]
            except ValueError:
                raise ValueError(
                    f"Invalid visible device IDs: {visible_devices}. "
                    "Please ensure they are integers separated by commas."
                )
            return visible_devices

    @staticmethod
    def get_ccl_backend():
        """Get the CCL backend."""
        return "hccl"

    @staticmethod
    def get_ccl_socket_ifname_env_var() -> str:
        """Get the network socket interface name environment variable.

        Returns:
            str: The network socket interface name environment variable.
        """
        return "HCCL_SOCKET_IFNAME"

    @staticmethod
    def get_torch_platform():
        """Get the PyTorch platform module."""
        import torch
        import torch_npu  # noqa: F401

        # torch.cuda.ipc_collect() exists for inter-process CUDA tensor cleanup;
        # torch_npu doesn't expose it (NPU has no equivalent IPC mechanism).
        # Scheduler call sites (collective_group, utils.utils) invoke
        # `Worker.torch_platform.ipc_collect()` unconditionally, so attach a
        # no-op when missing instead of guarding every call site.
        if not hasattr(torch.npu, "ipc_collect"):
            torch.npu.ipc_collect = lambda: None
        return torch.npu

    @staticmethod
    def get_device_type() -> str:
        """Get the device type."""
        return "npu"

    @staticmethod
    def setup_worker_torch() -> None:
        """Install the fused-kernel SDPA and rotary-embedding routes."""
        install_npu_sdpa_mask_cast()
        install_npu_fused_rotary()

    @staticmethod
    def get_accel_pg_options(options: Optional["CollectiveGroupOptions"]):
        """Get the accelerator CCL process group options."""
        return None

    # ------------------------------------------------------------------
    # Profiling API — in-process torch_npu profiler (CANN msprof)
    # ------------------------------------------------------------------

    @staticmethod
    def get_profiling_env_vars(
        profiling_cfg: "AscendNPUProfileConfig",
        output_prefix: str,
    ) -> dict[str, str]:
        """Return the env vars that configure the profiler inside the worker."""
        return {
            NPU_PROFILE_ENABLED_ENV: "1",
            NPU_PROFILE_OUT_DIR_ENV: os.path.dirname(output_prefix),
            NPU_PROFILE_NAME_ENV: os.path.basename(output_prefix),
            NPU_PROFILE_LEVEL_ENV: profiling_cfg.level,
            NPU_PROFILE_L2_ENV: "1" if profiling_cfg.l2_cache else "0",
            NPU_PROFILE_WITH_STACK_ENV: "1" if profiling_cfg.with_stack else "0",
            NPU_PROFILE_WITH_MODULES_ENV: "1" if profiling_cfg.with_modules else "0",
            NPU_PROFILE_RECORD_SHAPES_ENV: "1" if profiling_cfg.record_shapes else "0",
            NPU_PROFILE_MEMORY_ENV: "1" if profiling_cfg.profile_memory else "0",
        }

    @staticmethod
    def start_profiling(step_idx: Optional[int] = None) -> None:
        """Open the torch_npu profiler window for this worker.

        A worker without the profiling env vars set is not profiled, even
        though the runner dispatches the window to every compute group.
        """
        global _npu_step_profiler
        if os.environ.get(NPU_PROFILE_ENABLED_ENV) != "1":
            return
        if _npu_step_profiler is not None:
            return
        try:
            import torch_npu
            from torch_npu.profiler import AiCMetrics, ProfilerActivity, ProfilerLevel
        except ImportError:
            logger.warning(
                "Ascend profiling is configured for this worker but torch_npu "
                "is not installed; skipping the profiler window."
            )
            return
        if not torch_npu.npu.is_available():
            logger.warning(
                "Ascend profiling is configured for this worker but no NPU is "
                "available in it; skipping the profiler window."
            )
            return

        level_name = os.environ.get(NPU_PROFILE_LEVEL_ENV, "1").lower()
        profiler_level = {
            "none": ProfilerLevel.Level_none,
            "0": ProfilerLevel.Level0,
            "1": ProfilerLevel.Level1,
            "2": ProfilerLevel.Level2,
        }[level_name]
        out_dir = os.environ.get(NPU_PROFILE_OUT_DIR_ENV, os.getcwd())
        worker_name = os.environ.get(NPU_PROFILE_NAME_ENV, "rlinf_profile").replace(
            "%p", str(os.getpid())
        )
        if step_idx is not None:
            worker_name = f"{worker_name}_step{step_idx}"
        os.makedirs(out_dir, exist_ok=True)

        profiler = torch_npu.profiler.profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                dir_name=out_dir,
                worker_name=worker_name,
            ),
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                profiler_level=profiler_level,
                aic_metrics=(
                    AiCMetrics.PipeUtilization
                    if level_name in ("1", "2")
                    else AiCMetrics.AiCoreNone
                ),
                l2_cache=os.environ.get(NPU_PROFILE_L2_ENV) == "1",
                msprof_tx=True,
            ),
            with_stack=os.environ.get(NPU_PROFILE_WITH_STACK_ENV) == "1",
            with_modules=os.environ.get(NPU_PROFILE_WITH_MODULES_ENV) == "1",
            record_shapes=os.environ.get(NPU_PROFILE_RECORD_SHAPES_ENV) == "1",
            profile_memory=os.environ.get(NPU_PROFILE_MEMORY_ENV) == "1",
        )
        profiler.start()
        _npu_step_profiler = profiler
        logger.info(
            "Ascend profiler window opened at step %s (level=%s) -> %s",
            step_idx,
            level_name,
            os.path.join(out_dir, worker_name),
        )

    @staticmethod
    def stop_profiling() -> None:
        """Close the window and export the collected profile of this worker."""
        global _npu_step_profiler
        if _npu_step_profiler is None:
            return
        _npu_step_profiler.stop()
        _npu_step_profiler = None
        logger.info("Ascend profiler window closed.")

    @staticmethod
    def is_profiling_active() -> bool:
        """Return whether this worker has an open profiler window."""
        return _npu_step_profiler is not None

    @staticmethod
    @contextmanager
    def profiling_range(
        label: str,
        color: Optional[str] = None,
        domain: Optional[str] = None,
    ):
        """Mark the enclosed block with an mstx range while profiling is active."""
        if _npu_step_profiler is None:
            yield
            return
        from torch_npu.npu import mstx

        range_id = mstx.range_start(label)
        try:
            yield
        finally:
            mstx.range_end(range_id)
