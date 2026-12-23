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

import dataclasses
import random
from typing import Any, Literal, Sequence

import numpy as np
import torch

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.models.embodiment.openpi.env_io import EnvIO
from rlinf.models.embodiment.openpi.modules import gemma
from rlinf.models.embodiment.openpi.modules.model import (
    IMAGE_KEYS,
    Observation,
    preprocess_observation,
)
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.sampling import rl_sampler
from rlinf.models.embodiment.openpi.transforms.env import repack_env_obs
from rlinf.utils.logging import get_logger


@dataclasses.dataclass(frozen=True)
class Pi0RLConfig:
    """Static RL knobs read from ``actor.model.openpi`` in YAML."""

    add_value_head: bool = False
    noise_method: str = "flow_ode"
    noise_level: float = 0.0
    noise_logvar_range: tuple[float, float] = (0.08, 0.16)
    joint_logprob: bool = False
    ignore_last: bool = False
    value_after_vlm: bool = False
    value_vlm_mode: str = "mean_token"
    value_head_hidden_sizes: tuple[int, ...] | None = None
    detach_critic_input: bool = False
    chunk_critic_input: bool = False
    train_expert_only: bool = False
    is_nft: bool = False
    rl_mode: str = "default"
    config_name: str = ""
    device_image_normalization: bool = False
    vision_cache_id: str | None = None
    paired_rollout: bool = False
    lane_prefill: bool = False
    reuse_policy_inputs: bool = False

    def __post_init__(self) -> None:
        if self.reuse_policy_inputs and not (
            self.config_name == "pi05_libero"
            and self.lane_prefill
            and self.paired_rollout
            and self.vision_cache_id
            and self.device_image_normalization
            and self.train_expert_only
            and self.rl_mode == "default"
            and not self.is_nft
        ):
            raise ValueError(
                "Policy input reuse requires the validated pi05_libero prefill path"
            )
        if self.rl_mode not in {"default", "art"}:
            raise ValueError(
                f"openpi.rl_mode must be 'default' or 'art', got {self.rl_mode!r}"
            )
        if self.rl_mode == "art" and (
            self.is_nft or self.noise_method != "flow_ode" or self.noise_level != 0
        ):
            raise ValueError(
                "OpenPi ART requires is_nft=False, noise_method='flow_ode', "
                "and noise_level=0.0"
            )


class _SuffixReplay:
    """One static pi0.5 action-expert graph. Random draws and the SDE remain eager."""

    def __init__(self, model, inputs):
        from rlinf.utils.cuda_graph import (
            CUDAGraphManager,
            GraphCaptureSpec,
            clone_tensor_tree,
        )

        self.model = model
        self.manager = CUDAGraphManager(
            device=inputs["actions"].device, create_graph_pool=False
        )
        self.addresses = tuple(p.data_ptr() for p in model.parameters())
        self.validated_step = None
        self.shape = inputs["mask"].shape
        static = self._prepare(**inputs, index=0)

        def forward(data):
            outputs, _ = model.llm(
                [None, data["tokens"]],
                positions=data["positions"],
                mask=data["mask"],
                kv_cache=data["kv"],
                adarms_cond=[None, data["cond"]],
                prepared_rope=data["rope"],
            )
            return {"hidden": outputs[1][:, -model.action_horizon :].float()}

        token = gemma.capture_action_attention.set(True)
        stream = torch.npu.current_stream()
        try:
            self.spec = self.manager.capture(
                GraphCaptureSpec(
                    name="pi05_suffix",
                    func=forward,
                    inputs=clone_tensor_tree(static),
                    external_inputs=set(static),
                    warmup_iters=2,
                ),
                use_shared_pool=False,
            )
        finally:
            gemma.capture_action_attention.reset(token)
            torch.npu.set_stream(stream)
        get_logger().info("Suffix graph captured batch=%d width=%d", *self.shape)

    def _prepare(self, actions, time, kv, mask, index):
        # pi0.5 conditions on state via the prefix. Across iterations only
        # the noisy action tokens and the adaptive time embedding change.
        if index == 0:
            tokens, positions, attention, cond = self.model._suffix_inputs(
                None, actions, time, mask
            )
            rope = gemma._rope_sin_cos(
                positions,
                head_dim=self.model.llm.configs[0].head_dim,
                device=positions.device,
            )
            return {
                "tokens": tokens,
                "cond": cond,
                "mask": attention,
                "kv": kv,
                "positions": positions,
                "rope": rope,
            }
        tokens, _, _, cond = self.model.embed_suffix(None, actions, time)
        return {"tokens": tokens, "cond": cond}

    def run(self, actions, time, kv, mask, index):
        inputs = self._prepare(actions, time, kv, mask, index)
        return self.manager.replay("pi05_suffix", inputs)["hidden"].clone()


class Pi0RL(EnvIO, Pi0):
    """Flow RL (PPO / GRPO / NFT / ART) inheriting vendored Pi0."""

    def __init__(
        self,
        config: Pi0Config,
        *,
        num_steps: int = 10,
        action_chunk: int | None = None,
        action_env_dim: int | None = None,
        rl_cfg: Pi0RLConfig,
        config_name: str = "",
        state_indices: Sequence[int] | None = None,
        _calibration: Any = None,
    ):
        kwargs = {
            "num_steps": num_steps,
            "action_env_dim": action_env_dim,
            "action_chunk": action_chunk,
            "config_name": config_name or rl_cfg.config_name,
            "state_indices": state_indices,
        }
        if _calibration is None:
            super().__init__(config, **kwargs)
        else:
            _calibration.build(self, super().__init__, config, **kwargs)
        self.model_action_dim = self.action_dim
        self.rl_cfg = rl_cfg
        self.vision_exchange = None
        if rl_cfg.vision_cache_id:
            from rlinf.models.embodiment.openpi.vision_ipc import (
                RolloutPrefixCache,
                VisionExchange,
            )

            if not (
                config.pi05
                and rl_cfg.train_expert_only
                and not config.short_memory
                and not config.pytorch_numerics
                and rl_cfg.rl_mode == "default"
                and not rl_cfg.is_nft
                and rl_cfg.device_image_normalization
            ):
                raise ValueError("Vision reuse requires a frozen pi0.5 image tower")
            transport = RolloutPrefixCache(
                rl_cfg.vision_cache_id,
                1,
                1,
                2048,
                torch.bfloat16,
                capacity=(2 if rl_cfg.paired_rollout else 1) << 30,
                paired=rl_cfg.paired_rollout,
            )
            self.vision_exchange = VisionExchange(transport)
            if rl_cfg.lane_prefill:
                from rlinf.models.embodiment.openpi.lane_prefill import LanePrefill

                self.vision_exchange.prefill = LanePrefill(self.vision_exchange)
        self.global_step = 0
        self._suffix_graphs = {}
        self._suffix_disabled = False
        paligemma_width = gemma.get_config(config.paligemma_variant).width
        action_expert_width = gemma.get_config(config.action_expert_variant).width

        if rl_cfg.add_value_head:
            input_dim = (
                paligemma_width if rl_cfg.value_after_vlm else action_expert_width
            )
            hidden = (1024, 512, 256) if rl_cfg.value_after_vlm else (512, 256, 128)
            if any(
                name in rl_cfg.config_name
                for name in (
                    "pi05_maniskill",
                    "pi05_libero",
                    "pi05_droid_polaris",
                    "pi05_droid_robolab",
                )
            ):
                hidden = (1024, 512, 256)
            if rl_cfg.value_head_hidden_sizes is not None:
                hidden = tuple(rl_cfg.value_head_hidden_sizes)
            # Stay fp32 like OpenPI: action/value heads sit outside
            # paligemma_with_expert and are never converted to bf16.
            self.value_head = ValueHead(
                input_dim=input_dim,
                hidden_sizes=hidden,
                output_dim=1,
                activation="relu",
                bias_last=True,
            )

        if rl_cfg.noise_method == "flow_noise":
            from rlinf.models.embodiment.modules.explore_noise_net import (
                ExploreNoiseNet,
            )

            self.noise_head = ExploreNoiseNet(
                in_dim=action_expert_width,
                out_dim=self.model_action_dim,
                hidden_dims=[128, 64],
                activation_type="tanh",
                noise_logvar_range=list(rl_cfg.noise_logvar_range),
                noise_scheduler_type="learn",
            )

        self._mark_fsdp_wrap_names()

    def train(self, mode: bool = True) -> Pi0RL:
        """Keep the frozen vision encoder identical in rollout and actor replay."""
        super().train(mode)
        if self.rl_cfg.train_expert_only:
            self.img.eval()
        return self

    @property
    def _no_split_modules(self) -> list[str] | None:
        names = list(super()._no_split_modules or [])
        if self.rl_cfg.add_value_head:
            names.append("ValueHead")
        if self.rl_cfg.noise_method == "flow_noise":
            names.append("ExploreNoiseNet")
        return names

    def set_global_step(self, global_step: int) -> None:
        self.global_step = int(global_step)
        self._invalidate_suffix_graphs()

    def _invalidate_suffix_graphs(self):
        """Recheck values after any step or sync. Rebuild if tensor storage moved."""
        if not self._suffix_graphs:
            return
        current = tuple(p.data_ptr() for p in self.parameters())
        for width, graph in list(self._suffix_graphs.items()):
            if current != graph.addresses:
                graph.manager.destroy()
                del self._suffix_graphs[width]
                get_logger().info("Suffix storage replaced width=%d", width)
            else:
                graph.validated_step = None

    @staticmethod
    def _same_suffix(a, b):
        if a.shape != b.shape or a.dtype != torch.float32 or b.dtype != a.dtype:
            return False
        left = a.detach().cpu().contiguous()
        right = b.detach().cpu().contiguous()
        return bool(torch.isfinite(left).all()) and torch.equal(
            left.view(torch.int32), right.view(torch.int32)
        )

    def _graph_suffix(self, metadata, observation, actions, time, kv, mask, index):
        """Replay only the action expert, keeping all sampling and noise draws eager."""
        step, chunk, version = metadata
        width = mask.shape[1]
        tag = f"step={step} chunk={chunk} version={version} width={width}"
        graph = self._suffix_graphs.get(width)
        reference = None
        try:
            if graph is None:
                graph = _SuffixReplay(
                    self, {"actions": actions, "time": time, "kv": kv, "mask": mask}
                )
                self._suffix_graphs[width] = graph
            result = graph.run(actions, time, kv, mask, index)
            check = graph.validated_step != (step, version)
            if check:
                reference = self.run_suffix(observation, actions, time, kv, mask)
                if not self._same_suffix(reference, result):
                    raise ValueError("non-finite or unequal hidden states")
            if index == self.num_steps - 1:
                graph.validated_step = (step, version)
                get_logger().info(
                    "Suffix verified replay %s checked=%s iterations=%d rows=%d",
                    tag,
                    check,
                    self.num_steps,
                    mask.shape[0],
                )
            return result
        except Exception:
            self._suffix_disabled = True
            get_logger().exception("Suffix graph rejected %s iteration=%d", tag, index)
            if reference is not None:
                return reference
            return self.run_suffix(observation, actions, time, kv, mask)

    def _build_prefix_cache_for_actor(self, observation: Observation):
        """Prefix KV for actor recompute.

        ``train_expert_only`` freezes the VLM, so prefix must not record
        autograd. OpenPI gets this for free: paligemma is a separate module
        with ``requires_grad=False``. Here expert-0/1 share an FSDP Block, so
        a training prefix forward would keep 18 layers of fp32 attention
        (~2.5GiB/layer at micro_batch=128) and OOM. When the VLM is trained,
        prefix stays in the graph.
        """
        if self.rl_cfg.train_expert_only:
            with torch.no_grad():
                return self.build_prefix_cache(observation)
        return self.build_prefix_cache(observation)

    def _rl_observation(self, processed, role):
        """Move byte images first, checking each process against the CPU path."""
        verified = getattr(self, "_byte_rgb_verified", None)
        images = processed["image"]
        if (
            verified is False
            or not images
            or not all(
                isinstance(x, torch.Tensor)
                and x.device.type == "cpu"
                and x.dtype == torch.uint8
                for x in images.values()
            )
        ):
            return self._observation_dict_to_device(processed)
        moved = {key: x.to(self.device) for key, x in images.items()}
        candidate = self._observation_dict_to_device({**processed, "image": moved})
        if verified is None:
            # Observation.from_dict normalizes in place in the image mapping.
            # Use separate dicts even when the two paths share host tensors.
            reference = self._observation_dict_to_device(
                {**processed, "image": images.copy()}
            )
            values = torch.arange(256).to(torch.uint8)

            def normalize(x):
                return Observation.from_dict(
                    {"image": {"rgb": x}, "image_mask": {}, "state": processed["state"]}
                ).images["rgb"]

            def same_bits(x, y):
                return (
                    x.dtype == y.dtype == torch.float32
                    and x.shape == y.shape
                    and np.array_equal(
                        x.detach().cpu().numpy().view(np.uint32),
                        y.detach().cpu().numpy().view(np.uint32),
                    )
                )

            domain = same_bits(normalize(values), normalize(values.to(self.device)))
            batch = all(
                same_bits(candidate.images[k], reference.images[k]) for k in images
            )
            self._byte_rgb_verified = domain and batch
            get_logger().info(
                "Byte RGB verification role=%s domain256=%s first_batch=%s cameras=%d rows=%d elements=%d",
                role,
                domain,
                batch,
                len(images),
                next(iter(images.values())).shape[0],
                sum(x.numel() for x in images.values()),
            )
            if not self._byte_rgb_verified:
                return reference
        return candidate

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
        compute_values: bool = True,
        *,
        noise: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
        art_anchor_noise: torch.Tensor | None = None,
        env_name: str | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Sample action chunks; ``art_anchor_noise`` adds ``art_anchor`` in ART train mode."""
        suffix_request = kwargs.pop("suffix_request", None)
        del kwargs
        io_spec = self._env_io(env_name)
        repack_name = self.config_name if io_spec is None else io_spec.config_name
        repacked = repack_env_obs(
            repack_name,
            env_obs,
            select_state=self._select_configured_state,
        )
        processed = self.input_transform(repacked, transpose=False, env_name=env_name)
        if (
            mode == "train"
            and self.rl_cfg.device_image_normalization
            and self.device.type == "npu"
        ):
            observation = self._rl_observation(processed, "rollout")
        else:
            observation = self._observation_dict_to_device(processed)
        if mode == "eval":
            return self._predict_eval(
                observation, noise=noise, rng=rng, env_name=env_name
            )
        actions, result = self._predict_train(
            observation,
            noise=noise,
            rng=rng,
            compute_values=compute_values,
            art_anchor_noise=art_anchor_noise,
            env_name=env_name,
            suffix_request=suffix_request,
        )
        # Match OpenPI: stash raw env obs so the actor can re-transform.
        if self.rl_cfg.reuse_policy_inputs and suffix_request is not None:
            if self.device.type != "npu" or "publish_vision" not in result:
                raise RuntimeError(
                    "Policy input reuse requires a published vision batch"
                )
            result["forward_inputs"]["policy_state"] = (
                observation.state.detach().clone()
            )
        result["forward_inputs"].update(_clone_replay_obs(repacked))
        return actions, result

    def _predict_train(
        self,
        observation: Observation,
        *,
        noise: torch.Tensor | None,
        rng: torch.Generator | None,
        compute_values: bool,
        art_anchor_noise: torch.Tensor | None = None,
        env_name: str | None = None,
        suffix_request: tuple[int, int, int] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        rl_cfg = self.rl_cfg
        device = self.device
        io_spec = self._env_io(env_name)
        env_dim = self.action_env_dim if io_spec is None else io_spec.action_env_dim
        observation = preprocess_observation(observation, train=False)
        B = observation.state.shape[0]
        num_steps = self.num_steps

        if noise is None:
            noise = torch.randn(
                B,
                self.action_horizon,
                self.model_action_dim,
                device=device,
                dtype=torch.float32,
                generator=rng,
            )

        exchange = getattr(self, "vision_exchange", None)
        export = exchange is not None and suffix_request is not None
        vision = (
            {}
            if export and not self.training and exchange.eligible(self, observation)
            else None
        )
        if vision is None:
            prefix_out, prefix_mask, kv_cache = self.build_prefix_cache(observation)
        else:
            prefix_out, prefix_mask, kv_cache = self.build_prefix_cache(
                observation, vision=vision
            )
        vlm_value = None
        if rl_cfg.add_value_head and rl_cfg.value_after_vlm:
            vlm_value = rl_sampler.value_from_prefix(
                self.value_head, prefix_out, prefix_mask, mode=rl_cfg.value_vlm_mode
            )

        collect_nft = rl_cfg.is_nft
        collect_art = rl_cfg.rl_mode == "art"
        if art_anchor_noise is not None and not collect_art:
            raise ValueError(
                "art_anchor_noise requires openpi.rl_mode='art', "
                f"got {rl_cfg.rl_mode!r}."
            )
        noise_every_step = rl_cfg.joint_logprob or collect_nft or collect_art
        chosen = None
        if noise_every_step:
            chosen_per_step = torch.arange(num_steps, device=device)
            denoise_inds = chosen_per_step[None].expand(B, -1).contiguous()
        else:
            hi = num_steps - 2 if rl_cfg.ignore_last else num_steps - 1
            chosen = random.randint(0, max(hi, 0))
            denoise_inds = torch.full(
                (B, num_steps), chosen, device=device, dtype=torch.long
            )

        nft_state = self._init_nft_state(collect_nft, noise, num_steps, device)
        timesteps_cpu = rl_sampler.get_timesteps(num_steps, "cpu")
        timestep_values = timesteps_cpu.tolist()
        timesteps = timesteps_cpu.to(device)
        idx_step = torch.empty(B, device=device, dtype=torch.long)
        chains = [noise]
        log_probs: list[torch.Tensor] = []
        suffix_values: list[torch.Tensor] = []
        x_t = noise

        if rl_cfg.joint_logprob:
            log_probs.append(
                rl_sampler.gaussian_logprob(
                    x_t, torch.zeros_like(x_t), torch.ones_like(x_t)
                )
            )

        use_suffix_graph = (
            suffix_request is not None
            and not self.training
            and not torch.is_grad_enabled()
            and device.type == "npu"
            and self._config.pi05
            and rl_cfg.rl_mode == "default"
            and not rl_cfg.is_nft
            and not rl_cfg.joint_logprob
            and rl_cfg.noise_method == "flow_sde"
            and num_steps == 5
            and B == 32
            and self.action_horizon == 10
            and self.model_action_dim == 32
            and prefix_mask.shape[1] in (532, 533)
        )
        for idx in range(num_steps):
            method = (
                rl_cfg.noise_method if noise_every_step or idx == chosen else "flow_ode"
            )
            t_tensor = torch.full(
                (B,), timestep_values[idx], device=device, dtype=torch.float32
            )
            if use_suffix_graph and not self._suffix_disabled:
                suffix_act = self._graph_suffix(
                    suffix_request,
                    observation,
                    x_t,
                    t_tensor,
                    kv_cache,
                    prefix_mask,
                    idx,
                )
            else:
                suffix_act = self.run_suffix(
                    observation, x_t, t_tensor, kv_cache, prefix_mask
                )
            v_t = self.velocity_from_suffix(suffix_act).to(torch.float32)
            noise_std = None
            if method == "flow_noise":
                noise_std = self.noise_head(suffix_act).to(torch.float32)
            idx_step.fill_(idx)
            x_t_mean, x_t_std = rl_sampler.sample_mean_var(
                x_t.to(torch.float32),
                v_t,
                idx_step,
                noise_method=method,
                noise_level=rl_cfg.noise_level,
                num_steps=num_steps,
                noise_std=noise_std,
                timesteps=timesteps,
            )
            x_t_prev = x_t
            step_noise = torch.randn(
                x_t.shape, device=device, dtype=torch.float32, generator=rng
            )
            x_t = x_t_mean + step_noise * x_t_std
            self._update_nft_state(nft_state, idx, x_t_prev, v_t, x_t, method)
            log_probs.append(rl_sampler.gaussian_logprob(x_t, x_t_mean, x_t_std))
            chains.append(x_t)
            if compute_values and rl_cfg.add_value_head and not rl_cfg.value_after_vlm:
                suffix_values.append(
                    rl_sampler.value_from_suffix(
                        self.value_head,
                        suffix_act,
                        action_chunk=self.action_chunk,
                        chunk_critic_input=rl_cfg.chunk_critic_input,
                        detach_critic_input=rl_cfg.detach_critic_input,
                    )
                )

        x_0 = x_t
        chains_tensor = torch.stack(chains, dim=1).contiguous()
        log_probs_stacked = torch.stack(log_probs, dim=1)
        log_probs_stacked = log_probs_stacked[:, :, : self.action_chunk, :env_dim]
        if rl_cfg.joint_logprob:
            log_probs_picked = log_probs_stacked.mean(dim=1)
        else:
            log_probs_picked = log_probs_stacked[
                torch.arange(B, device=device), denoise_inds[:, 0]
            ]
        log_probs_picked = log_probs_picked.float().contiguous()

        if vlm_value is not None:
            prev_values = vlm_value[:, None].float().contiguous()
        elif suffix_values:
            prev_values = torch.stack(suffix_values, dim=1).mean(dim=1, keepdim=True)
        else:
            prev_values = torch.zeros((B, 1), device=device, dtype=torch.float32)

        actions = self.decode_actions(x_0, observation.state, env_name=env_name)

        forward_inputs: dict[str, torch.Tensor] = {
            "chains": chains_tensor,
            "denoise_inds": denoise_inds,
            "tokenized_prompt": observation.tokenized_prompt.contiguous(),
            "tokenized_prompt_mask": observation.tokenized_prompt_mask.contiguous(),
            "action": actions.reshape(B, -1).contiguous(),
            "model_action": x_0.reshape(B, -1).contiguous(),
        }
        if nft_state is not None:
            forward_inputs.update(nft_state)
            forward_inputs["nft_x0"] = x_0.detach()
        if collect_art:
            forward_inputs.update(
                art_endpoint=x_0[:, : self.action_chunk, :env_dim]
                .detach()
                .contiguous(),
                art_states=chains_tensor[:, :-1].detach().contiguous(),
                art_sigmas=timesteps[:-1][None].expand(B, -1).contiguous(),
                art_sigmas_next=timesteps[1:][None].expand(B, -1).contiguous(),
            )
            if art_anchor_noise is not None:
                forward_inputs["art_anchor"] = self._art_anchor(
                    observation,
                    art_anchor_noise,
                    kv_cache,
                    prefix_mask,
                    env_dim=env_dim,
                )

        result = {
            "prev_logprobs": log_probs_picked,
            "prev_values": prev_values,
            "forward_inputs": forward_inputs,
            "model_actions": x_0,
        }
        if export:
            result["publish_vision"] = (
                lambda sources: exchange.publish(vision, sources, observation)
                if exchange.prefill is not None
                else exchange.publish(vision, sources)
            )
        return actions, result

    def _art_anchor(
        self,
        observation: Observation,
        reference_noise: torch.Tensor,
        kv_cache: tuple,
        prefix_mask: torch.Tensor,
        *,
        env_dim: int | None = None,
    ) -> torch.Tensor:
        """Average the ODE endpoints of ``+reference_noise`` and ``-reference_noise``.

        Every row shares the reference noise, so the anchor depends on the
        observation and estimates its mean executed chunk; two endpoints need
        not equal the true mean. It draws no random numbers, so enabling it
        leaves sampled actions unchanged.
        """
        shape = (
            observation.state.shape[0],
            self.action_horizon,
            self.model_action_dim,
        )
        try:
            reference = torch.broadcast_to(
                reference_noise.to(device=self.device, dtype=torch.float32), shape
            )
        except RuntimeError as error:
            raise ValueError(
                f"art_anchor_noise must broadcast to {shape}, "
                f"got {tuple(reference_noise.shape)}."
            ) from error
        endpoint_sum = sum(
            self._flow_ode_endpoint(
                observation, sign * reference, kv_cache, prefix_mask
            )
            for sign in (1.0, -1.0)
        )
        anchor = 0.5 * endpoint_sum
        dim = self.action_env_dim if env_dim is None else env_dim
        return anchor[:, : self.action_chunk, :dim].contiguous()

    def _flow_ode_endpoint(
        self,
        observation: Observation,
        x_t: torch.Tensor,
        kv_cache: tuple,
        prefix_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Integrate the deterministic flow ODE from ``x_t`` with a cached prefix."""
        batch_size = x_t.shape[0]
        timesteps_cpu = rl_sampler.get_timesteps(self.num_steps, "cpu")
        timestep_values = timesteps_cpu.tolist()
        timesteps = timesteps_cpu.to(x_t.device)
        idx_step = torch.empty(batch_size, device=x_t.device, dtype=torch.long)
        for idx in range(self.num_steps):
            t_tensor = torch.full(
                (batch_size,),
                timestep_values[idx],
                device=x_t.device,
                dtype=torch.float32,
            )
            suffix_act = self.run_suffix(
                observation, x_t, t_tensor, kv_cache, prefix_mask
            )
            v_t = self.velocity_from_suffix(suffix_act).to(torch.float32)
            idx_step.fill_(idx)
            x_t, _ = rl_sampler.sample_mean_var(
                x_t.to(torch.float32),
                v_t,
                idx_step,
                noise_method="flow_ode",
                noise_level=0.0,
                num_steps=self.num_steps,
                timesteps=timesteps,
            )
        return x_t

    def _init_nft_state(
        self,
        collect: bool,
        x_t: torch.Tensor,
        num_steps: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor] | None:
        if not collect:
            return None
        return {
            "nft_step_index": torch.randint(
                0, num_steps, (x_t.shape[0],), device=device
            ),
            "nft_xcur": torch.zeros_like(x_t),
            "nft_v": torch.zeros_like(x_t),
            "nft_xnext": torch.zeros_like(x_t),
            "nft_noise_level": torch.zeros(
                x_t.shape[0], device=device, dtype=x_t.dtype
            ),
        }

    def _update_nft_state(
        self,
        nft_state: dict[str, torch.Tensor] | None,
        idx: int,
        x_t_prev: torch.Tensor,
        v_t: torch.Tensor,
        x_t: torch.Tensor,
        sample_method: str,
    ) -> None:
        if nft_state is None:
            return
        mask = nft_state["nft_step_index"] == idx
        if not mask.any():
            return
        mask_bc = mask[:, None, None]
        nft_state["nft_xcur"] = torch.where(
            mask_bc, x_t_prev.detach(), nft_state["nft_xcur"]
        )
        nft_state["nft_v"] = torch.where(mask_bc, v_t.detach(), nft_state["nft_v"])
        nft_state["nft_xnext"] = torch.where(
            mask_bc, x_t.detach(), nft_state["nft_xnext"]
        )
        level = 0.0 if sample_method == "flow_ode" else float(self.rl_cfg.noise_level)
        nft_state["nft_noise_level"] = torch.where(
            mask,
            torch.full_like(nft_state["nft_noise_level"], level),
            nft_state["nft_noise_level"],
        )

    @torch.no_grad()
    def _policy_replay(self, inputs, env_name):
        """Use the same resized RGB bytes, normalized state and token IDs as rollout."""
        exchange = self.vision_exchange
        if (
            not self.training
            or not self.pi05
            or self.device.type != "npu"
            or exchange is None
            or not exchange.enabled
            or exchange.prefill is None
            or exchange.prefill.step != self.global_step
            or "vision_ref" not in inputs
        ):
            raise RuntimeError("Invalid policy replay context")
        state = inputs["policy_state"]
        a = inputs["observation/image"]
        b = inputs["observation/wrist_image"]
        text = inputs["tokenized_prompt"]
        mask = inputs["tokenized_prompt_mask"]
        self._validate_policy_batch(a, b, state, text, mask)
        dev = state.device
        processed = {
            "image": dict(zip(IMAGE_KEYS, (a, b, torch.zeros_like(a)), strict=True)),
            "image_mask": {
                k: torch.full((32,), i != 2, device=dev, dtype=torch.bool)
                for i, k in enumerate(IMAGE_KEYS)
            },
            "state": state,
            "tokenized_prompt": text,
            "tokenized_prompt_mask": mask,
        }
        obs = preprocess_observation(
            self._observation_dict_to_device(processed), train=False
        )
        checked = exchange.prefill.used == 0
        if checked:
            ref = self._observation_from_forward_inputs(inputs, env_name=env_name)
            self._compare_policy_observations(obs, ref)
            if getattr(self, "_byte_rgb_verified", False) is not True:
                raise RuntimeError("Missing byte verification for policy replay")
        get_logger().info(
            "Policy replay step=%d card=%d offset=%d checked=%s tokens=%d",
            self.global_step,
            exchange.transport.device,
            exchange.prefill.used,
            checked,
            text.shape[1],
        )
        return obs

    @staticmethod
    def _validate_policy_batch(a, b, state, text, mask):
        if not (
            a.shape == b.shape == (32, 224, 224, 3)
            and a.dtype == b.dtype == torch.uint8
            and state.shape == (32, 32)
            and state.dtype == torch.float32
            and text.ndim == 2
            and text.shape == mask.shape
            and text.shape[0] == 32
            and text.shape[1] in (20, 21)
            and text.dtype in (torch.int32, torch.int64)
            and mask.dtype == torch.bool
            and a.device == b.device == state.device == text.device == mask.device
            and torch.isfinite(state).all().item()
        ):
            raise ValueError("Invalid policy replay geometry, device, or state")

    @staticmethod
    def _compare_policy_observations(obs, ref):
        from rlinf.models.embodiment.openpi.lane_prefill import _same

        for name in ("state", "tokenized_prompt", "tokenized_prompt_mask"):
            if not _same(getattr(obs, name), getattr(ref, name)):
                raise RuntimeError(f"Policy replay mismatch: {name}")
        for name in ("images", "image_masks"):
            x, y = getattr(obs, name), getattr(ref, name)
            if (
                set(x) != set(IMAGE_KEYS)
                or x.keys() != y.keys()
                or not all(_same(x[k], y[k]) for k in IMAGE_KEYS)
            ):
                raise RuntimeError(f"Policy replay mismatch: {name}")
        for name in (
            "token_ar_mask",
            "token_loss_mask",
            "pcd_xyz",
            "history_time_offsets",
        ):
            if (
                getattr(obs, name, None) is not None
                or getattr(ref, name, None) is not None
            ):
                raise RuntimeError(f"Unexpected policy input: {name}")

    def _observation_from_forward_inputs(
        self,
        forward_inputs: dict[str, torch.Tensor],
        *,
        env_name: str | None = None,
    ) -> Observation:
        """Rebuild the rollout observation so actor logprobs match sampling.

        Prefer raw ``observation/*`` tensors (OpenPI path): re-run
        ``input_transform`` then ``preprocess_observation``. Fall back to the
        older ``obs_image__*`` layout, assembling cameras in ``IMAGE_KEYS``
        order rather than ``dict`` iteration order.
        """
        has_raw_obs = any(key.startswith("observation/") for key in forward_inputs)
        if has_raw_obs:
            processed = self.input_transform(
                forward_inputs, transpose=False, env_name=env_name
            )
            if self.rl_cfg.device_image_normalization and self.device.type == "npu":
                observation = self._rl_observation(processed, "actor")
            else:
                observation = self._observation_dict_to_device(processed)
        else:
            images: dict[str, torch.Tensor] = {}
            image_masks: dict[str, torch.Tensor] = {}
            for name in IMAGE_KEYS:
                image_key = f"obs_image__{name}"
                if image_key in forward_inputs:
                    images[name] = forward_inputs[image_key]
                mask_key = f"obs_image_mask__{name}"
                if mask_key in forward_inputs:
                    image_masks[name] = forward_inputs[mask_key]
            for key, value in forward_inputs.items():
                if key.startswith("obs_image__"):
                    name = key[len("obs_image__") :]
                    images.setdefault(name, value)
                elif key.startswith("obs_image_mask__"):
                    name = key[len("obs_image_mask__") :]
                    image_masks.setdefault(name, value)
            observation = Observation(
                images=images,
                image_masks=image_masks,
                state=forward_inputs["obs_state"],
                tokenized_prompt=forward_inputs["tokenized_prompt"],
                tokenized_prompt_mask=forward_inputs["tokenized_prompt_mask"],
            )
        return preprocess_observation(observation, train=False)

    def forward(self, forward_type: ForwardType = ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        if forward_type == ForwardType.NFT:
            return self.nft_forward(**kwargs)
        if forward_type == ForwardType.ART:
            return self.art_forward(**kwargs)
        if forward_type == ForwardType.SFT:
            return super().sft_forward(**kwargs)
        raise NotImplementedError(
            f"{type(self).__name__} does not support forward_type={forward_type!r}."
        )

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        *,
        env_name: str | None = None,
        **kwargs,
    ):
        """PPO/GRPO recompute of logprobs and values from the stored chain."""
        rl_cfg = self.rl_cfg
        compute_values = kwargs.get("compute_values", True)
        chains = forward_inputs["chains"]
        denoise_inds = forward_inputs["denoise_inds"]
        B = chains.shape[0]
        device = chains.device
        io_spec = self._env_io(env_name)
        env_dim = self.action_env_dim if io_spec is None else io_spec.action_env_dim
        if rl_cfg.reuse_policy_inputs:
            observation = self._policy_replay(forward_inputs, env_name)
        else:
            observation = self._observation_from_forward_inputs(
                forward_inputs, env_name=env_name
            )

        exchange = getattr(self, "vision_exchange", None)
        vision = None
        if exchange is not None:
            with torch.no_grad():
                vision = exchange.fetch(
                    self, observation, forward_inputs.get("vision_ref")
                )
        if exchange is not None and getattr(exchange, "prefill", None) is not None:
            if vision is None:
                raise RuntimeError("Preloaded vision unavailable")
            with torch.no_grad():
                prefix_out, prefix_mask, kv_cache = exchange.prefill.take(
                    self, observation, vision
                )
        elif vision is None:
            prefix_out, prefix_mask, kv_cache = self._build_prefix_cache_for_actor(
                observation
            )
        else:
            with torch.no_grad():
                prefix_out, prefix_mask, kv_cache = self.build_prefix_cache(
                    observation, vision=vision
                )

        timesteps = rl_sampler.get_timesteps(self.num_steps, device)
        if rl_cfg.joint_logprob:
            num_recompute = self.num_steps
            initial = rl_sampler.gaussian_logprob(
                chains[:, 0].to(torch.float32),
                torch.zeros_like(chains[:, 0], dtype=torch.float32),
                torch.ones_like(chains[:, 0], dtype=torch.float32),
            )
            step_logprobs = [initial]
            step_entropy = [
                rl_sampler.gaussian_entropy(
                    torch.ones_like(chains[:, 0], dtype=torch.float32)
                )
            ]
        else:
            num_recompute = 1
            step_logprobs = []
            step_entropy = []

        suffix_values = []
        arange_B = torch.arange(B, device=device)
        for idx in range(num_recompute):
            denoise_ind = denoise_inds[:, idx].to(torch.long)
            chains_pre = chains[arange_B, denoise_ind]
            chains_next = chains[arange_B, denoise_ind + 1]
            t_input = timesteps[denoise_ind].to(torch.float32)
            suffix_act = self.run_suffix(
                observation, chains_pre, t_input, kv_cache, prefix_mask
            )
            v_t = self.velocity_from_suffix(suffix_act).to(torch.float32)
            noise_std = None
            if rl_cfg.noise_method == "flow_noise":
                noise_std = self.noise_head(suffix_act).to(torch.float32)
            x_t_mean, x_t_std = rl_sampler.sample_mean_var(
                chains_pre.to(torch.float32),
                v_t,
                denoise_ind,
                noise_method=rl_cfg.noise_method,
                noise_level=rl_cfg.noise_level,
                num_steps=self.num_steps,
                noise_std=noise_std,
                timesteps=timesteps,
            )
            step_logprobs.append(
                rl_sampler.gaussian_logprob(
                    chains_next.to(torch.float32), x_t_mean, x_t_std
                )
            )
            step_entropy.append(rl_sampler.gaussian_entropy(x_t_std))
            if compute_values and rl_cfg.add_value_head and not rl_cfg.value_after_vlm:
                suffix_values.append(
                    rl_sampler.value_from_suffix(
                        self.value_head,
                        suffix_act,
                        action_chunk=self.action_chunk,
                        chunk_critic_input=rl_cfg.chunk_critic_input,
                        detach_critic_input=rl_cfg.detach_critic_input,
                    )
                )

        log_probs = torch.stack(step_logprobs, dim=1)
        log_probs = log_probs[:, :, : self.action_chunk, :env_dim].float()
        if rl_cfg.joint_logprob:
            log_probs = log_probs.mean(dim=1)
        else:
            log_probs = log_probs[:, 0]

        if compute_values and rl_cfg.add_value_head and rl_cfg.value_after_vlm:
            values = rl_sampler.value_from_prefix(
                self.value_head, prefix_out, prefix_mask, mode=rl_cfg.value_vlm_mode
            )
        elif suffix_values:
            values = torch.stack(suffix_values, dim=1).mean(dim=1)
        else:
            values = torch.zeros(B, device=device, dtype=torch.float32)

        entropy = torch.stack(step_entropy, dim=1)
        entropy = entropy[:, :, : self.action_chunk, :env_dim]
        if rl_cfg.noise_method == "flow_noise":
            entropy = entropy.mean(dim=[1, 2, 3], keepdim=False)[:, None]
        else:
            entropy = torch.zeros((B, 1), device=device, dtype=torch.float32)
        return {
            "logprobs": log_probs.contiguous(),
            "values": values.float(),
            "entropy": entropy.float(),
        }

    def nft_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        *,
        env_name: str | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Predict NFT velocities on the configured action chunk."""
        result = self._velocity_forward(
            forward_inputs,
            kwargs["nft_inputs"],
            kwargs.get("compute_values", False),
            env_name=env_name,
        )
        result["v_theta"] = result["v_theta"][:, : self.action_chunk, :]
        return result

    def art_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        *,
        env_name: str | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Predict ART velocities over the full cached denoising state."""
        return self._velocity_forward(
            forward_inputs,
            kwargs["art_inputs"],
            False,
            env_name=env_name,
        )

    def _velocity_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        state_inputs: dict[str, torch.Tensor],
        compute_values: bool,
        *,
        env_name: str | None = None,
    ) -> dict[str, Any]:
        observation = self._observation_from_forward_inputs(
            forward_inputs, env_name=env_name
        )
        device = self.device
        x_t = state_inputs["x_t"].to(device)
        t = state_inputs["timesteps"].to(device)
        if t.dim() > 1:
            t = t.reshape(t.shape[0], -1)[:, 0]
        prefix_out, prefix_mask, kv_cache = self._build_prefix_cache_for_actor(
            observation
        )
        suffix_act = self.run_suffix(observation, x_t, t, kv_cache, prefix_mask)
        v_theta = self.velocity_from_suffix(suffix_act)
        result: dict[str, Any] = {"v_theta": v_theta, "x_t": x_t, "timesteps": t}
        if compute_values and self.rl_cfg.add_value_head:
            if self.rl_cfg.value_after_vlm:
                result["values"] = rl_sampler.value_from_prefix(
                    self.value_head,
                    prefix_out,
                    prefix_mask,
                    mode=self.rl_cfg.value_vlm_mode,
                )[:, None]
            else:
                result["values"] = rl_sampler.value_from_suffix(
                    self.value_head, suffix_act, action_chunk=self.action_chunk
                )[:, None]
        return result


def _clone_replay_obs(repacked: dict[str, Any]) -> dict[str, Any]:
    """Clone env-repacked tensors for ``forward_inputs`` (skip the prompt)."""
    cloned: dict[str, Any] = {}
    for key, value in repacked.items():
        if key == "prompt":
            continue
        if torch.is_tensor(value):
            cloned[key] = value.detach().contiguous()
        elif isinstance(value, np.ndarray):
            cloned[key] = torch.from_numpy(np.ascontiguousarray(value))
        else:
            cloned[key] = value
    return cloned
