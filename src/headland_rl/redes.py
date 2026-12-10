"""Piezas de red para entrenar con las entradas escaladas y con normalizacion por capas (experimento 14).

ObsScaler: primera capa FIJA que lleva cada entrada a [-1, 1] con los limites del espacio de observacion
(posiciones en metros de -10 a 20, parametros privilegiados en [0, 1]...). No tiene nada que aprender ni
estadisticas que guardar aparte: va dentro del modelo, asi que PPO.load y el examen no cambian.

ActorCriticLN: la politica de SB3 con LayerNorm entre cada capa lineal y su tanh, en la rama de la politica y
en la del critico.

Se activan en la configuracion (`ppo: {norm_obs: true, layer_norm: true}`); apagadas, el entrenamiento es el de
siempre (`MlpPolicy`).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class ObsScaler(BaseFeaturesExtractor):
    """obs -> (obs - centro) / semiancho, con los limites de `observation_space` (deben ser finitos)."""

    def __init__(self, observation_space: spaces.Box):
        n = int(np.prod(observation_space.shape))
        super().__init__(observation_space, features_dim=n)
        lo = np.asarray(observation_space.low, np.float32).reshape(-1)
        hi = np.asarray(observation_space.high, np.float32).reshape(-1)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (hi > lo).all()):
            raise ValueError("ObsScaler necesita limites finitos y con hi > lo en todas las entradas")
        self.register_buffer("centro", torch.as_tensor((hi + lo) / 2.0))
        self.register_buffer("semiancho", torch.as_tensor((hi - lo) / 2.0))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs.flatten(1) - self.centro) / self.semiancho


class MlpLN(nn.Module):
    """Como MlpExtractor de SB3 (ramas separadas de politica y critico), con LayerNorm antes de cada activacion."""

    def __init__(self, feature_dim: int, net_arch, activation_fn: type[nn.Module]):
        super().__init__()
        if isinstance(net_arch, dict):
            pi, vf = list(net_arch.get("pi", [])), list(net_arch.get("vf", []))
        else:
            pi = vf = list(net_arch)

        def rama(capas: list[int]) -> tuple[nn.Sequential, int]:
            mods: list[nn.Module] = []
            d = feature_dim
            for h in capas:
                mods += [nn.Linear(d, h), nn.LayerNorm(h), activation_fn()]
                d = h
            return nn.Sequential(*mods), d

        self.policy_net, self.latent_dim_pi = rama(pi)
        self.value_net, self.latent_dim_vf = rama(vf)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class ActorCriticLN(ActorCriticPolicy):
    """MlpPolicy de SB3 con LayerNorm en las capas ocultas."""

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = MlpLN(self.features_dim, self.net_arch, self.activation_fn)
