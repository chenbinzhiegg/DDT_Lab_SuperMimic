"""Portable D1H physics. Import local URDF inertias and collisions, never write to assets."""

import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

JOINTS = [
    f"{side}_{part}_joint"
    for side in ("FL", "FR")
    for part in ("hip", "thigh", "calf", "foot")
]
HOME = np.array([0.0, 0.8, -1.5, 0.0] * 2)
SCALE = np.array([0.25, 0.5, 0.5, 5.0] * 2)
LEGS = [0, 1, 2, 4, 5, 6]
DT = 0.002


def asset():
    roots = [
        Path(__file__).resolve().parents[2] / "DDT_Lab_EGG/ddt_ros2_control/urdfs",
        Path.home() / "Documents/GitHub/ddt_ros2_control/urdfs",
    ]
    if os.getenv("DDT_MODEL_DIR"):
        roots = [Path(os.environ["DDT_MODEL_DIR"]).expanduser()]
    for root in roots:
        path = root / "d1h_description/urdf/robot.urdf"
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError("设置 DDT_MODEL_DIR 指向包含 d1h_description 的 urdfs 目录")


def build(visual=False, obstacles=(), egg=False):
    path = asset()
    robot = ET.parse(path).getroot()
    for link in robot.findall("link"):
        for item in link.findall("visual"):
            if not visual:
                link.remove(item)
    opt = ET.SubElement(robot, "mujoco")
    ET.SubElement(
        opt,
        "compiler",
        discardvisual="false" if visual else "true",
        meshdir=str(path.parents[1] / "meshes") + "/",
        strippath="true",
    )
    ET.SubElement(robot, "link", name="world")
    joint = ET.SubElement(robot, "joint", name="floating", type="floating")
    ET.SubElement(joint, "parent", link="world")
    ET.SubElement(joint, "child", link="base_link")
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "d1h.xml"
        raw = mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
        mj.mj_saveLastXML(str(xml), raw)
        tree = ET.parse(xml).getroot()
    ET.SubElement(
        tree, "option", timestep=str(DT), integrator="implicitfast", cone="elliptic"
    )
    world = tree.find("worldbody")
    ET.SubElement(
        world,
        "geom",
        type="plane",
        size="0 0 .05",
        name="floor",
        friction="1 .005 .001",
    )
    for name, pos, size, color in obstacles:
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            pos=" ".join(map(str, pos)),
            size=" ".join(map(str, size)),
            rgba=" ".join(map(str, (*color, 1))),
        )
    if visual:
        assets = tree.find("asset")
        ET.SubElement(
            assets,
            "texture",
            name="grid",
            type="2d",
            builtin="checker",
            width="512",
            height="512",
            rgb1=".21 .27 .34",
            rgb2=".24 .31 .38",
            mark="edge",
            markrgb=".32 .39 .46",
        )
        ET.SubElement(
            assets,
            "material",
            name="ground",
            texture="grid",
            texrepeat="1 1",
            texuniform="true",
        )
        world.find("geom[@name='floor']").set("material", "ground")
        ET.SubElement(
            world,
            "light",
            pos="1 -2 5",
            dir="-.2 .4 -1",
            type="directional",
            diffuse=".65 .62 .59",
        )
        for geom in world.findall(".//body/geom"):
            if geom.get("type") != "mesh":
                geom.set("rgba", "0 0 0 0")
    actuators = ET.SubElement(tree, "actuator")
    for i, name in enumerate(JOINTS):
        wheel = i % 4 == 3
        kw = {"joint": name, "forcerange": "-20 20" if wheel else "-80 80"}
        if wheel:
            ET.SubElement(actuators, "velocity", kv=".6", **kw)
        else:
            ET.SubElement(
                actuators, "position", kp="600" if i % 4 == 0 else "400", kv="8", **kw
            )
    m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    if m.nq != 15 or [m.joint(i).name for i in range(1, 9)] != JOINTS:
        raise ValueError("D1H URDF 关节不匹配")
    if egg:
        # Isaac 的隐式执行器已包含 Kd，避免再叠加 URDF 的被动阻尼。
        m.dof_damping[6:] = 0
        m.dof_frictionloss[6:] = 0
        m.jnt_actfrcrange[[4, 8]] = [-20, 20]
        # 机器人只与场景碰撞，保留外观网格的无碰撞属性。
        robot_geom = (m.geom_bodyid != 0) & (m.geom_contype != 0)
        m.geom_contype[robot_geom] = 2
        m.geom_conaffinity[robot_geom] = 1
    return m


def reset(m, d):
    mj.mj_resetData(m, d)
    d.qpos[2] = 0.46
    d.qpos[7:] = HOME
    d.ctrl[:] = HOME
    mj.mj_forward(m, d)


def state(d):
    R = d.xmat[1].reshape(3, 3)
    return np.concatenate(
        (
            R.T @ d.qvel[:3],
            d.qvel[3:6],
            -R[2],
            d.qpos[2:3],
            d.qpos[7:][LEGS],
            d.qvel[6:][LEGS],
            d.qvel[[9, 13]],
        )
    )


class MacLab:
    """Single-process CPU vector environment with separate physics state per robot."""

    def __init__(self, args):
        self.m = build()
        self.envs = [mj.MjData(self.m) for _ in range(args.envs)]
        self.rng = np.random.default_rng(args.seed)
        self.ref = args.ref
        self.guidance = args.guidance
        self.controller = args.controller
        self.age = np.zeros(args.envs, dtype=int)
        self.goals = np.zeros((args.envs, 2), dtype=np.float32)
        self.poses = []
        for d in self.envs:
            reset(self.m, d)
            if self.ref is None:
                d.qvel[4] = self.rng.uniform(-0.1, 0.1)
                mj.mj_forward(self.m, d)

    def collect(self, model, steps, noise, teacher=False):
        import torch

        from .core import balance

        if teacher:
            raise ValueError("NP3O 教师只在 Isaac Lab 使用")
        rows = []
        self.poses = [self.envs[0].qpos.copy()]
        s = torch.tensor(np.stack([state(d) for d in self.envs]), dtype=torch.float32)
        with torch.no_grad():
            for i in range(steps):
                mask = self.age % 100 == 0
                self.goals[mask] = self.rng.uniform(-0.75, 0.75, (int(mask.sum()), 2))
                g = (
                    torch.tensor(self.goals)
                    if self.ref is None
                    else self.ref[i, 1:3].expand(len(s), 2)
                )
                if self.guidance:
                    from .track import guide

                    q = torch.tensor(
                        np.stack([d.qpos[:7] for d in self.envs]), dtype=s.dtype
                    )
                    g = guide(self.ref[i], q[:, :2], q[:, 3:7])
                a = balance(s, g) if self.controller == "feedback" else model.act(s, g)
                if noise:
                    a = (a + noise * model.limit * torch.randn_like(a)).clamp(
                        -model.limit, model.limit
                    )
                ctrl = HOME + a.numpy() * SCALE
                term = torch.zeros(len(s), dtype=torch.bool)
                self.age += 1
                timeout = torch.tensor(self.age >= 1000)
                batch = []
                for j, d in enumerate(self.envs):
                    d.ctrl[:] = ctrl[j]
                    mj.mj_step(self.m, d, nstep=10)
                    mj.mj_forward(self.m, d)
                    term[j] = bool(d.xmat[1, 8] < 0.7 or d.qpos[2] < 0.24)
                    if term[j] or timeout[j]:
                        reset(self.m, d)
                        self.age[j] = 0
                    batch.append(state(d))
                self.poses.append(self.envs[0].qpos.copy())
                y = torch.tensor(np.stack(batch), dtype=torch.float32)
                rows.append((s, a, y, g, term | timeout, term))
                s = y
        return {
            k: torch.stack(v, 1)
            for k, v in zip(("s", "a", "next", "goal", "done", "term"), zip(*rows))
        }

    def close(self):
        pass
