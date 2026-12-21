"""Network components for training with scaled inputs and layer normalisation (experiment 14).

ObsScaler: a FIXED first layer that maps each input to [-1, 1] using the observation-space bounds
(positions in metres from -10 to 20, privileged parameters in [0, 1]...). It has nothing to learn and no
statistics to store separately: it lives inside the model, so PPO.load and the evaluation are unchanged.

ActorCriticLN: the SB3 policy with LayerNorm between each linear layer and its tanh, in both the policy
and the critic branches.

They are enabled in the config (`ppo: {norm_obs: true, layer_norm: true}`); when off, training is the
usual one (`MlpPolicy`).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


def _rename_legacy_buffers(state_dict, prefix, *args) -> None:
    """Models saved before the translation call the buffers `centro` and `semiancho`."""
    for old, new in (("centro", "centre"), ("semiancho", "half_width")):
        if prefix + old in state_dict:
            state_dict[prefix + new] = state_dict.pop(prefix + old)


class ObsScaler(BaseFeaturesExtractor):
    """obs -> (obs - centre) / half-width, using the `observation_space` bounds (they must be finite)."""

    def __init__(self, observation_space: spaces.Box):
        n = int(np.prod(observation_space.shape))
        super().__init__(observation_space, features_dim=n)
        lo = np.asarray(observation_space.low, np.float32).reshape(-1)
        hi = np.asarray(observation_space.high, np.float32).reshape(-1)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (hi > lo).all()):
            raise ValueError("ObsScaler needs finite bounds with hi > lo for every input")
        self.register_buffer("centre", torch.as_tensor((hi + lo) / 2.0))
        self.register_buffer("half_width", torch.as_tensor((hi - lo) / 2.0))
        self._register_load_state_dict_pre_hook(_rename_legacy_buffers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs.flatten(1) - self.centre) / self.half_width


class MlpLN(nn.Module):
    """Like SB3's MlpExtractor (separate policy and critic branches), with LayerNorm before each activation."""

    def __init__(self, feature_dim: int, net_arch, activation_fn: type[nn.Module]):
        super().__init__()
        if isinstance(net_arch, dict):
            pi, vf = list(net_arch.get("pi", [])), list(net_arch.get("vf", []))
        else:
            pi = vf = list(net_arch)

        def branch(layers: list[int]) -> tuple[nn.Sequential, int]:
            mods: list[nn.Module] = []
            d = feature_dim
            for h in layers:
                mods += [nn.Linear(d, h), nn.LayerNorm(h), activation_fn()]
                d = h
            return nn.Sequential(*mods), d

        self.policy_net, self.latent_dim_pi = branch(pi)
        self.value_net, self.latent_dim_vf = branch(vf)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class ActorCriticLN(ActorCriticPolicy):
    """SB3 MlpPolicy with LayerNorm in the hidden layers."""

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = MlpLN(self.features_dim, self.net_arch, self.activation_fn)
