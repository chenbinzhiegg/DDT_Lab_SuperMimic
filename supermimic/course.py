"""Deterministic MuJoCo obstacle benchmarks. Time-scheduled PD targets, simulation only."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .mj import DT, asset, build, reset, state
from .protocol import fingerprint

NAMES = {
    "stairs": "连续低台阶",
    "platform": "跳上平台",
    "hurdle": "跳越横栏",
    "gap": "跨越浅沟",
}
HEIGHT = {"stairs": 0.02, "platform": 0.12, "hurdle": 0.12, "gap": 0.06}
BLUE = (0.10, 0.49, 0.60)
AMBER = (1.0, 0.41, 0.07)


def geometry(task, h):
    if task == "stairs":
        return [
            (
                f"step{i + 1}",
                (0.85 + i * 0.5 + length / 2, 0, h * (i + 1) / 2),
                (length / 2, 0.75, h * (i + 1) / 2),
                BLUE if i % 2 == 0 else (0.20, 0.60, 0.69),
            )
            for i, length in enumerate([0.5, 0.5, 0.5, 0.5, 3])
        ]
    if task == "platform":
        return [("platform", (3.41, 0, h / 2), (2, 0.8, h / 2), BLUE)]
    if task == "gap":
        return [
            ("start", (-0.36, 0, h / 2), (1.68, 0.8, h / 2), BLUE),
            ("finish", (3.5, 0, h / 2), (2, 0.8, h / 2), BLUE),
        ]
    if task == "hurdle":
        return [("bar", (1.41, 0, h - 0.01), (0.012, 0.55, 0.01), AMBER)] + [
            (f"post{i}", (1.41, y, h / 2), (0.022, 0.022, h / 2), AMBER)
            for i, y in enumerate([-0.55, 0.55])
        ]
    raise ValueError(task)


def command(t, s, jump):
    v = 0.85 * max(0.0, min(1.0, t - 0.5, 5.5 - t))
    speed = v / 0.087 + 100 * (s[6] + 0.01) + 12 * s[4] + 55 * (s[0] - v)
    u = t - 2.6
    depth = 0.28
    if not jump:
        bend = 0.0
    elif u < 0:
        bend = depth * min(1, max(0, (u + 0.4) / 0.35))
    elif u < 0.08:
        bend = -0.44
    elif u < 0.22:
        bend = depth
    else:
        bend = max(0, depth * (1 - (u - 0.22) / 0.14))
    offset = 0.126 if jump and 0 <= u < 0.08 else 0
    return np.array(
        [0, 0.8 + bend / 2 + offset, -1.5 - bend, np.clip(speed, -20, 20)] * 2
    )


def simulate(task, h, export=None):
    if not 0.02 <= h <= 0.3:
        raise ValueError("高度应在 0.02 到 0.30 米之间")
    obs = geometry(task, h)
    m = build(obstacles=obs)
    d = mj.MjData(m)
    reset(m, d)
    if task == "gap":
        d.qpos[2] += h
        mj.mj_forward(m, d)
    bodies = [m.body(side + "_foot").id for side in ("FL", "FR")]
    touched = set()
    traces = []
    poses = [d.qpos.copy()]
    states = [state(d)]
    controls = []
    peak_rate = 0.0
    fallen = False
    for i in range(325):
        d.ctrl[:] = command(i * 0.02, state(d), task != "stairs")
        controls.append(d.ctrl.copy())
        for _ in range(10):
            mj.mj_step(m, d)
            contact = False
            for pair in d.contact.geom:
                for gid in pair:
                    if m.geom_bodyid[gid] == 0:
                        contact = True
                        touched.add(m.geom(gid).name)
            peak_rate = max(
                peak_rate, float(np.abs(d.qvel[[6, 7, 8, 10, 11, 12]]).max())
            )
            mj.mj_forward(m, d)
            foot = d.xpos[bodies]
            traces.append(
                [
                    d.time,
                    d.qpos[0],
                    d.qpos[2],
                    foot[:, 2].min() - 0.087,
                    d.xmat[1, 8],
                    d.qvel[0],
                    int(contact),
                    foot[:, 0].min(),
                    foot[:, 0].max(),
                ]
            )
            fallen |= bool(d.xmat[1, 8] < 0.7 or d.qpos[2] < 0.24)
        poses.append(d.qpos.copy())
        states.append(state(d))
    r = np.array(traces)
    # Require both wheels past the obstacle, upright after braking and supported.
    passed = bool(
        not fallen
        and r[-1, 7] > (2.95 if task == "stairs" else 1.7)
        and abs(r[-1, 5]) < 0.1
        and r[-50:, 6].mean() > 0.8
    )
    if task == "hurdle":
        passed &= not bool(touched - {"floor"})
    elif task == "gap":
        passed &= "floor" not in touched and "finish" in touched
    elif task == "stairs":
        passed &= all(name in touched for name, *_ in obs)
    else:
        passed &= "platform" in touched
    metrics = {
        "task": task,
        "height": h,
        "passed": passed,
        "fallen": fallen,
        "touched": sorted(touched),
        "final_x_m": float(r[-1, 1]),
        "final_v_m_s": float(r[-1, 5]),
        "peak_leg_rad_s": peak_rate,
        "peak_wheel_bottom_m": float(r[:, 3].max()),
        "airborne_s": float((r[100:, 6] == 0).sum() * DT),
        "urdf": fingerprint(asset()),
    }
    if export is not None:
        export.mkdir(parents=True, exist_ok=False)
        from .mj import HOME, JOINTS, SCALE

        np.savez_compressed(
            export / "reference.npz",
            state=states,
            qpos=poses,
            control=controls,
            action=(np.array(controls) - HOME) / SCALE,
            joints=JOINTS,
            contact=r[:, 6].astype(bool),
            dt=DT,
            control_dt=DT * 10,
        )
        metrics["mujoco_version"] = mj.__version__
        metrics["geometry"] = obs
    return metrics, np.array(poses), r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=NAMES)
    parser.add_argument("--height", type=float)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    metrics, q, r = simulate(
        a.task, HEIGHT[a.task] if a.height is None else a.height, a.out
    )
    np.save(a.out / "qpos.npy", q)
    np.savetxt(
        a.out / "physics.csv",
        r,
        delimiter=",",
        fmt="%.8f",
        comments="",
        header="t,x,z,wheel_bottom,up_z,vx,contact,wheel_x_min,wheel_x_max",
    )
    (a.out / "result.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    main()
