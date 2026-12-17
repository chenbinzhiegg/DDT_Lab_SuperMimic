# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play / evaluate a checkpoint trained with NP3O."""

import argparse
import importlib
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description='Play a checkpoint trained with NP3O.')
parser.add_argument('--task', type=str, required=True, help='Gym task ID.')
parser.add_argument('--num_envs', type=int, default=50, help='Number of envs for playback.')
parser.add_argument('--checkpoint', type=str, default=None, help='Absolute checkpoint path (overrides auto-resolve).')
parser.add_argument('--load_run', type=str, default='.*', help='Run dir regex when --checkpoint is omitted.')
parser.add_argument('--load_checkpoint', type=str, default=r'model_.*\.pt', help='Checkpoint filename regex.')
parser.add_argument('--video', action='store_true', help='Record the first episode to an mp4 file.')
parser.add_argument('--video_length', type=int, default=400, help='Video length in policy steps (50 Hz).')
parser.add_argument('--video_dir', type=str, default=None, help='Output dir (default: <checkpoint_dir>/videos/play).')
parser.add_argument('--cam_eye', type=float, nargs=3, default=None, help='Camera position when recording.')
parser.add_argument('--cam_lookat', type=float, nargs=3, default=None, help='Camera target when recording.')
parser.add_argument(
    '--export_policy', action='store_true',
    help='Export the loaded policy as TorchScript + ONNX next to the checkpoint and exit.',
)
parser.add_argument(
    '--export_dir', type=str, default=None,
    help='Override export directory (defaults to <checkpoint_dir>/exported).',
)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()

# video recording needs offscreen cameras even when running headless
if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import ddt_lab.tasks  # noqa: F401  -- registers tasks
import gymnasium as gym
import torch
from isaaclab_tasks.utils import get_checkpoint_path

from ddt_lab.algorithms.np3o import IsaacLabNP3OWrapper, OnConstraintPolicyRunner


def _resolve_runner_cfg(entry_point: str) -> dict:
    module_name, attr = entry_point.split(':')
    obj = getattr(importlib.import_module(module_name), attr)
    cfg = obj() if callable(obj) else obj
    if not isinstance(cfg, dict):
        raise TypeError(f"NP3O cfg entry point '{entry_point}' must return a dict")
    return cfg


def main():
    spec = gym.spec(args_cli.task)
    runner_cfg = _resolve_runner_cfg(spec.kwargs['np3o_cfg_entry_point'])
    env_cfg_entry = spec.kwargs['env_cfg_entry_point']
    env_cfg = env_cfg_entry() if callable(env_cfg_entry) else env_cfg_entry
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if args_cli.checkpoint is not None:
        ckpt = args_cli.checkpoint
    else:
        log_root = os.path.abspath(os.path.join('logs', 'np3o', runner_cfg['runner']['experiment_name']))
        ckpt = get_checkpoint_path(log_root, args_cli.load_run, args_cli.load_checkpoint)
    print(f'[INFO] loading checkpoint: {ckpt}')

    if args_cli.video:
        # frame the robot instead of the default far-away (7.5, 7.5, 7.5) view
        env_cfg.viewer.origin_type = 'env'
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.eye = tuple(args_cli.cam_eye) if args_cli.cam_eye is not None else (1.3, 1.3, 0.85)
        env_cfg.viewer.lookat = tuple(args_cli.cam_lookat) if args_cli.cam_lookat is not None else (0.0, 0.0, 0.38)
        # hide the velocity-command arrow so it does not float over the scene
        env_cfg.commands.base_velocity.debug_vis = False

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode='rgb_array' if args_cli.video else None)

    if args_cli.video:
        video_folder = args_cli.video_dir or os.path.join(os.path.dirname(ckpt), 'videos', 'play')
        os.makedirs(video_folder, exist_ok=True)
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=video_folder,
            step_trigger=lambda step: step == 0,
            video_length=args_cli.video_length,
            fps=50,
            disable_logger=True,
        )
        print(f'[INFO] recording {args_cli.video_length} steps to {video_folder}')

    env = IsaacLabNP3OWrapper(env, device=args_cli.device or 'cuda:0')

    runner = OnConstraintPolicyRunner(env, runner_cfg, log_dir=None, device=args_cli.device or 'cuda:0')

    runner.load(ckpt, load_optimizer=False)

    # Always export the JIT/ONNX policy next to the checkpoint (matches the
    # pre-NP3O scripts/rsl_rl/play.py behavior). Skip on --export_policy off
    # would be a one-line guard; we keep it on by default since it's cheap.
    export_dir = args_cli.export_dir or os.path.join(os.path.dirname(ckpt), 'exported')
    runner.alg.actor_critic.save_torch_jit_policy(export_dir, args_cli.device or 'cuda:0')
    if args_cli.export_policy:
        # --export_policy explicitly requested: skip rollout, just export.
        env.env.close()
        return

    policy = runner.get_inference_policy(args_cli.device or 'cuda:0')
    obs = env.get_observations()
    step = 0
    while simulation_app.is_running():
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _, _, _ = env.step(actions)
        step += 1
        if args_cli.video and step >= args_cli.video_length:
            break
    env.env.close()


if __name__ == '__main__':
    main()
    simulation_app.close()
