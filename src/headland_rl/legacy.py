"""Loading checkpoints saved before the code base was translated to English.

Models trained before version 1.0 refer to modules, network attributes and
configuration fields by their former Spanish names. This module lets them load
unchanged:

* ``install()`` maps the former module paths (for example ``headland_rl.redes``)
  to the current ones, so pickled Stable-Baselines3 policies can be unpickled.
  It is called when ``headland_rl`` is imported.
* ``remap_state_dict`` and ``remap_config`` rename the stored keys.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys

# former module path -> current module path
MODULES = {
    "headland_rl.redes": "headland_rl.networks",
    "headland_rl.envs.mapa": "headland_rl.envs.local_map",
    "headland_rl.envs.fisica_mujoco": "headland_rl.envs.mujoco_physics",
    "headland_rl.envs.reservada": "headland_rl.envs.held_out",
    "headland_rl.classical.identificacion": "headland_rl.classical.identification",
    "headland_rl.classical.bombilla": "headland_rl.classical.bulb_turn",
}

# former attribute name -> current one, for parameters and buffers of saved networks
STATE_DICT_NAMES = {
    "centro": "centre",
    "semiancho": "half_width",
    "cuerpo": "body",
    "accion": "action",
    "modo": "mode",
    "mano_pos": "hand_pos",
    "mano_rumbo": "hand_heading",
    "norma": "norm",
    "Q_lenta": "Q_slow",
    "escala": "scale",
    "mem_fin": "mem_end",
    "casillas": "cells",
    "escala_obs": "obs_scale",
}

# former configuration field -> current one (latent world model, experiments 21-39)
CONFIG_FIELDS = {
    "repetir": "action_repeat",
    "w_fin": "w_end",
    "mapa": "local_map",
    "mapa_out": "map_out",
    "tramos": "segments",
}


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str):
        self.target = target

    def create_module(self, spec):
        return importlib.import_module(self.target)

    def exec_module(self, module):
        pass


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in MODULES:
            return importlib.util.spec_from_loader(fullname, _AliasLoader(MODULES[fullname]))
        return None


def install() -> None:
    """Lets ``import headland_rl.redes`` (and the other former paths) resolve to the current modules."""
    if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
        sys.meta_path.append(_AliasFinder())


def remap_key(key: str) -> str:
    return ".".join(STATE_DICT_NAMES.get(part, part) for part in key.split("."))


def remap_state_dict(state: dict) -> dict:
    """Returns ``state`` with former attribute names replaced by the current ones."""
    return {remap_key(k): v for k, v in state.items()}


def remap_config(cfg: dict) -> dict:
    """Returns a saved configuration dict with former field names replaced by the current ones."""
    return {CONFIG_FIELDS.get(k, k): v for k, v in cfg.items()}
