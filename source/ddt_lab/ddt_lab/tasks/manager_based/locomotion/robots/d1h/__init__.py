# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents, flat_env_cfg, jump_env_cfg, jump_flat_env_cfg, rough_env_cfg

##
# Register Gym environments. Each task is wired to NP3O (BarlowTwins-PPO).
# Stock PPO is no longer supported on these tasks because the policy obs is now
# 3D (history_length=10, flatten_history_dim=False) — the upstream
# rsl_rl ``ActorCritic`` cannot consume that shape.
##

gym.register(
    id="DDT-Velocity-Flat-D1H-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.D1HFlatEnvCfg,
        "np3o_cfg_entry_point": f"{agents.__name__}.np3o_cfg:d1h_flat_np3o_runner_cfg",
    },
)

gym.register(
    id="DDT-Velocity-Flat-D1H-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.D1HFlatEnvCfg_PLAY,
        "np3o_cfg_entry_point": f"{agents.__name__}.np3o_cfg:d1h_flat_np3o_runner_cfg",
    },
)

gym.register(
    id="DDT-Velocity-Rough-D1H-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": rough_env_cfg.D1HRoughEnvCfg,
        "np3o_cfg_entry_point": f"{agents.__name__}.np3o_cfg:d1h_rough_np3o_runner_cfg",
    },
)

gym.register(
    id="DDT-Velocity-Rough-D1H-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": rough_env_cfg.D1HRoughEnvCfg_PLAY,
        "np3o_cfg_entry_point": f"{agents.__name__}.np3o_cfg:d1h_rough_np3o_runner_cfg",
    },
)

gym.register(
    id="DDT-Jump-Spin-Flat-D1H-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": jump_env_cfg.D1HJumpSpinEnvCfg,
        "np3o_cfg_entry_point": f"{agents.__name__}.np3o_cfg:d1h_jump_spin_np3o_runner_cfg",
    },
)

gym.register(
    id="DDT-Jump-Spin-Flat-D1H-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": jump_env_cfg.D1HJumpSpinEnvCfg_PLAY,
        "np3o_cfg_entry_point": f"{agents.__name__}.np3o_cfg:d1h_jump_spin_np3o_runner_cfg",
    },
)

gym.register(
    id="DDT-Jump-Flat-D1H-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": jump_flat_env_cfg.D1HJumpFlatEnvCfg,
        "np3o_cfg_entry_point": f"{agents.__name__}.np3o_cfg:d1h_jump_np3o_runner_cfg",
    },
)

gym.register(
    id="DDT-Jump-Flat-D1H-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": jump_flat_env_cfg.D1HJumpFlatEnvCfg_PLAY,
        "np3o_cfg_entry_point": f"{agents.__name__}.np3o_cfg:d1h_jump_np3o_runner_cfg",
    },
)
