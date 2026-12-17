"""Isaac Lab 适配。仅在 Linux 仿真命令中启动 Omniverse。"""

import importlib
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TASK = "DDT-Velocity-Flat-D1H-v0"


def assets():
    path = (
        Path(
            os.environ.get(
                "DDT_MODEL_DIR", ROOT.parent / "DDT_Lab_EGG/ddt_ros2_control/urdfs"
            )
        )
        .expanduser()
        .resolve()
    )
    if not (path / "d1h_description/urdf/robot.urdf").is_file():
        raise FileNotFoundError(
            f"{path} 缺少 D1H，请设置 DDT_MODEL_DIR 指向 Linux 原项目的 ddt_ros2_control/urdfs"
        )
    from xml.etree import ElementTree

    urdf = path / "d1h_description/urdf/robot.urdf"
    tree = ElementTree.parse(urdf)
    for mesh in tree.iter("mesh"):
        name = mesh.attrib["filename"]
        file = path / name[10:] if name.startswith("package://") else urdf.parent / name
        if not file.is_file():
            raise FileNotFoundError(file)
    os.environ["DDT_MODEL_DIR"] = str(path)


class Lab:
    def __init__(self, args):
        assets()
        self.ref = args.ref.to(args.device) if args.ref is not None else None
        self.guidance = args.guidance
        sys.path.insert(0, str(ROOT / "source/ddt_lab"))
        from isaaclab.app import AppLauncher

        self.launcher = AppLauncher(headless=not args.gui, device=args.device)
        import ddt_lab.tasks

        if not Path(ddt_lab.__file__).resolve().is_relative_to(ROOT / "source/ddt_lab"):
            raise ImportError(ddt_lab.__file__)
        print("ddt_lab", ddt_lab.__file__, flush=True)
        import gymnasium as gym

        spec = gym.spec(TASK)
        cfg = spec.kwargs["env_cfg_entry_point"]()
        cfg.scene.num_envs = args.envs
        cfg.sim.device = args.device
        cfg.seed = args.seed
        if args.legacy_flat:
            from isaaclab.actuators import DCMotorCfg

            cfg.scene.robot.actuators["legs"] = DCMotorCfg(
                joint_names_expr=[".*(hip|thigh|calf)_joint"],
                stiffness=40.0,
                damping=1.0,
                effort_limit=80.0,
                saturation_effort=80.0,
                velocity_limit=20.0,
                friction=0.0,
            )
        cmd = cfg.commands.base_velocity
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.debug_vis = False
        self.env = gym.make(TASK, cfg=cfg)
        self.base = self.env.unwrapped
        self.robot = self.base.scene["robot"]
        self.ids, names = self.robot.find_joints(cfg.joint_names, preserve_order=True)
        if (
            list(names) != list(cfg.joint_names)
            or self.base.action_manager.total_action_dim != 8
        ):
            raise RuntimeError("D1H 关节顺序或动作维度不匹配")
        print("动作", self.base.action_manager, names, flush=True)
        self.teacher = None
        if args.teacher:
            from ddt_lab.algorithms.np3o import (
                IsaacLabNP3OWrapper,
                OnConstraintPolicyRunner,
            )

            mod, attr = spec.kwargs["np3o_cfg_entry_point"].split(":")
            runner_cfg = getattr(importlib.import_module(mod), attr)
            runner = OnConstraintPolicyRunner(
                IsaacLabNP3OWrapper(self.env, device=args.device),
                runner_cfg() if callable(runner_cfg) else runner_cfg,
                log_dir=None,
                device=args.device,
            )
            runner.load(args.teacher, load_optimizer=False)
            self.teacher = runner.get_inference_policy(args.device)
        self.obs = self.env.reset(seed=args.seed)[0]["policy"]

        print("policy", self.obs.shape, flush=True)

    def state(self):
        d = self.robot.data
        q, dq = d.joint_pos[:, self.ids], d.joint_vel[:, self.ids]
        leg = [0, 1, 2, 4, 5, 6]
        z = d.root_pos_w[:, 2:3] - self.base.scene.env_origins[:, 2:3]
        return torch.cat(
            (
                d.root_lin_vel_b,
                d.root_ang_vel_b,
                d.projected_gravity_b,
                z,
                q[:, leg],
                dq[:, leg],
                dq[:, [3, 7]],
            ),
            -1,
        )

    @torch.no_grad()
    def collect(self, m, steps, noise, teacher=False):
        rows = []
        ref = getattr(self, "ref", None)
        if ref is not None:
            from .track import guide, yaw_of

            def pose():
                d = self.robot.data
                return torch.cat(
                    (d.root_pos_w[:, :2], yaw_of(d.root_quat_w)[:, None]), 1
                )

            initial = pose()
            samples = [initial]
            theta = initial[:, 2]
            c, sn = theta.cos(), theta.sin()
        for i in range(steps):
            s = self.state()
            goal = self.base.command_manager.get_command("base_velocity")[:, [0, 2]]
            if ref is not None:
                goal = ref[i, 1:3].expand(len(s), 2)
                if self.guidance:
                    dx, dy, yaw = (samples[-1] - initial).unbind(-1)
                    local = torch.stack((c * dx + sn * dy, c * dy - sn * dx), 1)
                    z = torch.zeros_like(yaw)
                    quat = torch.stack(((yaw / 2).cos(), z, z, (yaw / 2).sin()), 1)
                    goal = guide(ref[i], local, quat)
            a = self.teacher(self.obs) if teacher else m.act(s, goal)
            if noise:
                a = a + torch.randn_like(a) * noise * m.limit
            obs, _, term, timeout, _ = self.env.step(a)
            self.obs = obs["policy"]
            if ref is not None:
                samples.append(pose())
            rows.append((s, a, self.state(), goal, term | timeout, term.clone()))
        if ref is not None:
            self.poses = torch.stack(samples, 1).cpu()
        return {
            k: torch.stack(v, 1).cpu()
            for k, v in zip(("s", "a", "next", "goal", "done", "term"), zip(*rows))
        }

    def close(self):
        self.env.close()
        self.launcher.app.close()
