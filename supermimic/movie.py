"""Offline 25 fps MuJoCo replay from saved 50 Hz generalized coordinates."""

import argparse
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .mj import asset, build
from .protocol import fingerprint

TEAL = "#51edc2"
GOLD = "#ffc47c"
MUTE = "#9db0c6"
INK = "#0d1929"


@lru_cache(None)
def font(n):
    return ImageFont.truetype(
        os.getenv("CJK_FONT", "/System/Library/Fonts/STHeiti Medium.ttc"), n
    )


def label(d, xy, text, n=20, fill="white", anchor="lm"):
    d.text(xy, text, font=font(n), fill=fill, anchor=anchor)


def replay(folder, dest, preview=False):
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["profile"] != "mj-pd-v1:" + fingerprint(asset()) or cfg["envs"] != 1:
        raise ValueError("只支持同一 URDF 的单环境 MuJoCo 回放")
    poses = np.load(folder / "qpos.npy", allow_pickle=False)
    rows = np.loadtxt(folder / "track.csv", delimiter=",", skiprows=1)
    if len(rows) != len(poses) - 1 or not rows[:, 2].all():
        raise ValueError("轨迹发生重置，不能渲染成连续成功案例")
    names = {"s": "双移线", "spin": "原地转向 360°", "eight": "8 字绕行"}
    task = Path(cfg["reference"]).stem.split("_")[1]
    title = names.get(task, "轨迹跟踪")
    controller = (
        "反馈控制"
        if cfg["controller"] == "feedback"
        else ("反馈 + 神经网络修正" if cfg["residual"] else "神经网络")
    )
    controller += "  /  位姿闭环" if cfg.get("guidance") else "  /  速度指令"
    m = build(True)
    m.vis.global_.offwidth = 960
    m.vis.global_.offheight = 720
    m.vis.quality.offsamples = 2
    m.vis.quality.shadowsize = 1024
    for i in range(m.ngeom):
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            body = m.geom_bodyid[i]
            m.geom_rgba[i, :3] = {
                5: (0.085, 0.115, 0.16),
                9: (0.085, 0.115, 0.16),
                2: (0.04, 0.58, 0.52),
                6: (0.04, 0.58, 0.52),
                4: (0.16, 0.25, 0.33),
                8: (0.16, 0.25, 0.33),
            }.get(body, (0.82, 0.87, 0.93))
    data = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth = 123
    cam.elevation = -27
    cam.distance = 1.48
    # Plan view uses the same metric scale on both axes.
    points = np.vstack([rows[:, 3:5], rows[:, 5:7]])
    center = (points.max(0) + points.min(0)) / 2
    scale = min(
        328 / max(np.ptp(points[:, 0]), 0.1), 240 / max(np.ptp(points[:, 1]), 0.1)
    )

    def project(p):
        return (p - center) * [scale, -scale] + [1078, 316]

    ref = project(rows[:, 3:5]).tolist()
    act = project(rows[:, 5:7]).tolist()
    bg = Image.new("RGB", (1280, 720), INK)
    text = ImageDraw.Draw(bg)
    label(text, (908, 43), "D1H    /    MUJOCO", 22, TEAL)
    label(text, (908, 96), title, 33)
    label(text, (908, 143), controller, 18, MUTE)
    text.rounded_rectangle((901, 182, 1255, 454), 14, fill="#16273c")
    for x in range(918, 1254, 32):
        for y in range(200, 450, 32):
            text.point((x, y), fill="#688198")
    if task == "spin":
        text.ellipse((984, 222, 1172, 410), outline="#3e536a", width=2)
    else:
        text.line([tuple(z) for z in ref], fill=GOLD, width=6)
    label(text, (910, 483), "━  目标", 19, GOLD)
    label(text, (1060, 483), "━  仿真", 19, TEAL)
    for y, name in [(543, "前进速度"), (594, "转向角速度"), (645, "位置误差")]:
        label(text, (910, y), name, 19, MUTE)

    def frame(i, r):
        data.qpos[:] = poses[i + 1]
        mj.mj_forward(m, data)
        cam.lookat[:] = [*data.qpos[:2], 0.28]
        r.update_scene(data, camera=cam)
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
        im = bg.copy()
        im.paste(Image.fromarray(r.render()).crop((0, 0, 874, 720)))
        d = ImageDraw.Draw(im)
        if task == "spin":
            for angle, color, rad in [
                (
                    2
                    * np.pi
                    * min(1, max(0, np.sum(rows[: i + 1, 10]) * 0.02 / (2 * np.pi))),
                    GOLD,
                    94,
                ),
                (rows[i, 7], TEAL, 76),
            ]:
                d.line(
                    (1078, 316, 1078 + rad * np.cos(angle), 316 - rad * np.sin(angle)),
                    color,
                    6,
                )
        else:
            if i:
                d.line([tuple(z) for z in act[: i + 1]], TEAL, 3)
            x, y = act[i]
            d.ellipse((x - 6, y - 6, x + 6, y + 6), TEAL, "white", 2)
        for y, s in [
            (543, f"{rows[i, 9]:+.2f} m/s"),
            (594, f"{rows[i, 11]:+.2f} rad/s"),
            (645, f"{100 * rows[i, 12]:.1f} cm"),
        ]:
            label(d, (1246, y), s, 23, "white", "rm")
        d.rounded_rectangle((25, 25, 245, 71), 12, fill=INK)
        label(d, (43, 49), f"{rows[i, 1]:05.2f}  /  {rows[-1, 1]:05.2f} s", 20)
        d.rectangle((0, 714, 1280 * (i + 1) / len(rows), 719), TEAL)
        return im

    with mj.Renderer(m, 720, 960) as r:
        frame(len(rows) // 2, r).save(dest.with_suffix(".png"))
        if preview:
            return
        cmd = [
            os.getenv("FFMPEG", "ffmpeg"),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x720",
            "-r",
            "25",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
            for i in range(1, len(rows), 2):
                p.stdin.write(frame(i, r).tobytes())
        if p.returncode:
            raise RuntimeError("视频编码失败")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    replay(args.folder, args.dest, args.preview)
