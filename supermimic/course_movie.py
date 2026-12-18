"""Replay a full obstacle trial and a slowed side view from the same qpos samples."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .course import NAMES, geometry
from .challenge import TASKS
from .mj import asset, build
from .movie import GOLD, INK, MUTE, TEAL, label
from .protocol import fingerprint


def replay(folder, dest, sync=False):
    result = json.loads((folder / "result.json").read_text())
    task, h = result["task"], result["height"]
    if result["urdf"] != fingerprint(asset()):
        raise ValueError("模型 URDF 已变更")
    q = np.load(folder / "qpos.npy", allow_pickle=False)
    data = np.loadtxt(folder / "physics.csv", delimiter=",", skiprows=1)
    obs = result["geometry"] if "geometry" in result else geometry(task, h)
    m = build(True, obs, egg=task in TASKS)
    m.vis.global_.offwidth = 1280
    m.vis.global_.offheight = 720
    m.vis.quality.offsamples = 2
    for i in range(m.ngeom):
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            m.geom_rgba[i, :3] = {
                5: (0.085, 0.115, 0.16),
                9: (0.085, 0.115, 0.16),
                2: (0.04, 0.58, 0.52),
                6: (0.04, 0.58, 0.52),
                4: (0.16, 0.25, 0.33),
                8: (0.16, 0.25, 0.33),
            }.get(m.geom_bodyid[i], (0.82, 0.87, 0.93))
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    detail = {}
    if task == "double":
        detail[task] = f"2 级 × {h * 100:g} cm"
    elif task == "duck":
        detail[task] = f"净高 {h * 100:g} cm"
    elif task == "rough":
        detail[task] = f"峰高 {h * 100:g} cm"
    elif task == "stairs":
        detail[task] = f"5 级 × {h * 100:g} cm"
    elif task == "gap":
        detail[task] = f"宽 18 cm  /  深 {h * 100:g} cm"
    else:
        detail[task] = f"高 {h * 100:g} cm"

    method = {"six": "六关节策略 · 示范 + BPTT", "inverse": "逆动力学初始化", "learned": "世界模型训练的差动屈膝", "zero": "对称站姿，无差动"}.get(
        result.get("controller"), "定时动作 + 平衡反馈"
    )

    def frame(i, slow):
        d.qpos[:] = q[i]
        mj.mj_forward(m, d)
        cam.azimuth = (173 if task == "rough" else 90) if slow else 118
        cam.elevation = -9 if slow else -22
        cam.distance = 1.66 if slow else 2.3
        cam.lookat[:] = [q[i, 0] + (0.06 if slow else 0.28), 0, 0.34]
        renderer.update_scene(d, camera=cam)
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
        im = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(im)
        draw.rectangle((0, 0, 1280, 82), INK)
        label(draw, (32, 41), "D1H   /   " + (TASKS | NAMES)[task], 31)
        label(draw, (405, 42), detail[task], 22, GOLD)
        label(draw, (1245, 42), "MuJoCo    /    " + method, 21, MUTE, "rm")
        draw.rounded_rectangle((28, 105, 260, 154), 12, fill=INK)
        label(
            draw,
            (44, 130),
            f"{i * 0.02:04.2f} s    " + ("0.25 × 慢放" if slow else "1.00 × 原速"),
            20,
            TEAL,
        )
        if task in TASKS:
            # 与渲染的同一帧对齐，显示实际关节角相对默认姿势的变化。
            draw.rounded_rectangle((958, 106, 1252, 254), 12, fill=INK)
            label(draw, (976, 130), "相对站姿 (°)      左腿       右腿", 17, MUTE)
            for j, (name, home) in enumerate(zip(("髋", "大腿", "小腿"), (0, .8, -1.5))):
                line = 164 + 33*j
                label(draw, (980, line), name, 19)
                for k in (0, 1):
                    val = np.degrees(q[i, 7+4*k+j] - home)
                    label(draw, (1146+82*k, line), f"{val:+.1f}", 20, TEAL, "rm")
        row = data[i * 10 - 1]
        draw.rectangle((0, 626, 1280, 720), INK)
        status = "接触" if row[6] else "腾空"
        for x, name, val in [
            (35, "水平位置", f"{row[1]:.2f} m"),
            (307, "机身高度", f"{row[2] * 100:.1f} cm"),
            (572, "轮底高度", f"{row[3] * 100:.1f} cm"),
            (850, "状态", status),
        ]:
            label(draw, (x, 651), name, 17, MUTE)
            label(draw, (x, 687), val, 24)
        if i > 315:
            label(
                draw,
                (1225, 675),
                "通过" if result["passed"] else "未通过",
                27,
                TEAL if result["passed"] else GOLD,
                "rm",
            )
        draw.rectangle((0, 715, 1280 * i / 325, 719), TEAL)
        return im

    cmd = [
        os.getenv("FFMPEG", "ffmpeg"),
        "-loglevel",
        "error",
        "-y",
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
    with (
        mj.Renderer(m, 720, 1280) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc,
    ):
        frame({"stairs":155,"high":137,"double":211,"duck":137,"rough":150}.get(task,143), False).save(dest.with_suffix(".png"))
        for i in range(1, 326, 2):
            proc.stdin.write(frame(i, False).tobytes())
        if task != "stairs":
            for i in (range(108, 231) if sync or task == "double" else range(111, 181)):
                proc.stdin.write(frame(i, True).tobytes() * 2)
    if proc.returncode:
        raise RuntimeError("编码失败")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--sync", action="store_true", help="统一慢放区间")
    a = p.parse_args()
    replay(a.folder, a.dest, a.sync)
