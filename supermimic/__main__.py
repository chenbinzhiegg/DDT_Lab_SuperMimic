"""从项目根目录执行 python -m supermimic --help。"""

import argparse
import json
import time
from pathlib import Path

import torch

from .core import Agent, Windows, evaluate, improve, split, update
from .lesson import synthetic
from .protocol import fingerprint, load_reference, resolve, validate

LIVE = ("collect", "train", "play")


def parse():
    p = argparse.ArgumentParser(description="D1H 平地速度实验")
    p.add_argument("mode", choices=(*LIVE, "demo", "world", "policy", "eval"))
    for key in ("teacher", "data", "resume", "out"):
        p.add_argument("--" + key, type=Path)
    for k, v in {
        "envs": 32,
        "steps": 64,
        "rounds": 5,
        "updates": 50,
        "horizon": 8,
        "batch": 128,
        "width": 128,
        "seed": 42,
        "replay": 8,
    }.items():
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--noise", type=float, default=0.12)
    p.add_argument("--gui", action="store_true")
    p.add_argument(
        "--legacy-flat", action="store_true", help="仅用于复查旧平地 DCMotor 基线"
    )
    p.add_argument("--device")
    p.add_argument("--backend", choices=("isaac", "mj"), default="isaac")
    p.add_argument("--controller", choices=("actor", "feedback"), default="actor")
    p.add_argument("--reference", type=Path, help="play 以 CSV 时间轴替代随机指令")
    p.add_argument("--trust-old", action="store_true", help="已人工核实旧文件来源")
    p.add_argument("--residual", action="store_true", help="MuJoCo 轮速残差策略")
    p.add_argument("--guidance", action="store_true", help="使用仿真位姿修正速度指令")
    a = p.parse_args()
    if a.guidance and not a.reference:
        p.error("--guidance 需要 --reference")
    a.ref = None
    if a.reference:
        if a.mode != "play":
            p.error("--reference 用于 play")
        if a.teacher:
            p.error("NP3O 历史观测含内部随机指令，不支持直接覆盖为参考轨迹")
        a.ref = load_reference(a.reference)
        a.steps = len(a.ref) - 1
    if a.mode in LIVE and a.backend == "mj":
        if a.teacher or a.legacy_flat or a.gui or a.device not in (None, "cpu"):
            p.error("mj 仅支持 CPU 无界面及默认执行器，不加载 NP3O")
        a.device = "cpu"
    if a.controller == "feedback" and (
        a.mode not in ("collect", "play") or a.backend != "mj" or a.resume
    ):
        p.error("feedback 用于 mj collect/play，无需权重")
    if a.mode == "demo" and a.resume:
        p.error("demo 使用随机初始化")
    if a.controller == "feedback" and a.residual:
        p.error("feedback 基线不加载神经网络")
    if a.mode == "collect" and a.teacher and a.resume:
        p.error("collect 只能指定单一控制器")
    if a.mode == "train" and a.resume and a.teacher:
        p.error("续训请勿重复注入第一轮 Teacher")
    if a.mode == "train" and a.envs < 2:
        p.error("训练至少需要两个环境")
    if not 0 <= a.noise < float("inf"):
        p.error("噪声不能为负")
    if (
        min(a.envs, a.steps, a.rounds, a.updates, a.horizon, a.batch, a.width, a.replay)
        <= 0
    ):
        p.error("训练规模参数须为正整数")
    if a.mode in ("world", "policy", "eval") and not a.data:
        p.error("离线模式需要 --data")
    if a.mode in ("policy", "eval") and not a.resume:
        p.error("请用 --resume 指定已训练的世界模型")
    if (
        a.mode == "play"
        and a.controller == "actor"
        and bool(a.resume) == bool(a.teacher)
    ):
        p.error("play 请指定 --resume 或 --teacher 其中一个")
    if a.teacher and a.mode not in LIVE:
        p.error("--teacher 仅用于 Isaac Lab")
    if a.data and a.mode not in ("world", "policy", "eval"):
        p.error("--data 仅用于离线模式，在线训练用 --resume 加载已有模型")
    a.device = a.device or ("cuda:0" if a.mode in LIVE else "cpu")
    a.out = a.out or Path("experiments") / f"{a.mode}-{time.time_ns()}"
    return a


def save(obj, path, profile):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)
    path.with_suffix(".meta.json").write_text(
        json.dumps({"profile": profile, "sha256": fingerprint(path)})
    )


def score(d):
    valid = ~d["done"]
    if not valid.any():
        return {
            "vx_mae": None,
            "yaw_rate_mae": None,
            "term_per_1000": 1000 * d["term"].float().mean().item(),
        }
    e = (d["next"][valid][:, [0, 5]] - d["goal"][valid]).abs().mean(0)
    return {
        "vx_mae": e[0].item(),
        "yaw_rate_mae": e[1].item(),
        "term_per_1000": 1000 * d["term"].float().mean().item(),
    }


def run(a, lab):
    start = time.monotonic()

    def log(**row):
        row["elapsed_s"] = round(time.monotonic() - start, 3)
        if a.device.startswith("cuda"):
            row["torch_peak_mib"] = torch.cuda.max_memory_allocated(a.device) // 2**20
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (a.out / "metrics.jsonl").open("a") as f:
            print(line, file=f)

    ck = (
        torch.load(a.resume, map_location="cpu", weights_only=True)
        if a.resume
        else None
    )
    m = Agent(a.width, residual=a.residual).to(a.device)
    opts = [
        torch.optim.Adam(net.parameters(), lr=lr)
        for net, lr in zip((m.world, m.actor, m.critic), (0.001, 0.0003, 0.001))
    ]
    if ck:
        m.load_state_dict(ck["model"])
        for opt, state in zip(opts, ck["opts"]):
            opt.load_state_dict(state)
    if a.mode in ("collect", "play"):
        d = lab.collect(m, a.steps, 0 if a.mode == "play" else a.noise, bool(a.teacher))
        if a.mode == "collect":
            save(d, a.out / "data.pt", a.profile)
        extra = {}
        if a.ref is not None:
            from .track import measure

            poses = lab.poses
            if a.backend == "mj":
                import numpy as np

                q = np.stack(poses)
                np.save(a.out / "qpos.npy", q)
                w, x, y, z = q[:, 3:7].T
                yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                poses = torch.tensor(
                    np.column_stack((q[:, :2], yaw)), dtype=torch.float32
                )[None]
            extra = measure(a.out, a.ref, poses, d)
        if a.ref is not None:
            # 失败后的重置不属于同一次轨迹。速度 MAE 针对原始参考指令。
            d = dict(
                d,
                done=d["done"].int().cumsum(1) > 0,
                goal=a.ref[:-1, 1:3].expand_as(d["goal"]),
            )
        log(**score(d), **extra)
        return
    if a.mode == "demo":
        d = synthetic(a.envs, a.steps)
        save(d, a.out / "demo.pt", a.profile)
    elif not lab:
        d = torch.load(a.data, map_location="cpu", weights_only=True)
    if not lab:
        validate(d)
    blocks = []
    for i in range(a.rounds):
        stats = {}
        if lab:
            teacher = bool(a.teacher and i == 0)
            blocks.append(lab.collect(m, a.steps, a.noise, teacher))
            validate(blocks[-1])
            blocks = blocks[-a.replay :]
            stats = dict(
                source="teacher" if teacher else "actor",
                transitions=(i + 1) * a.steps * a.envs,
                **score(blocks[-1]),
            )
            # 各块按环境维拼接，不把两次采集的边界当连续时间。
            parts = [split(b) for b in blocks]
            dtrain = {k: torch.cat([p[0][k] for p in parts]) for k in blocks[0]}
            dval = parts[-1][1]
        elif i == 0:
            dtrain, dval = split(d)
        if lab or i == 0:
            train = Windows(dtrain, a.horizon)
            if a.mode == "eval":
                torch.manual_seed(a.seed)
            val = Windows(dval, a.horizon).sample(a.batch, a.device)
            log(round=i, phase="before", **stats, **evaluate(m, val))
        if a.mode == "eval":
            return
        if a.mode != "policy":
            for _ in range(a.updates):
                s, act, y, _ = train.sample(a.batch, a.device)
                pred = m.rollout(s[:, 0], act)
                loss = ((pred - y) / m.scale).square().mean()
                update(loss, m.world, opts[0])
            stats["world_loss"] = loss.item()
        if a.mode != "world":
            for _ in range(a.updates):
                s, _, _, g = train.sample(a.batch, a.device)
                stats.update(improve(m, s[:, 0], g[:, 0], a.horizon, *opts[1:]))
        log(round=i, phase="after", **stats, **evaluate(m, val))
        save(
            {
                "model": m.state_dict(),
                "opts": [o.state_dict() for o in opts],
                "width": m.width,
                "residual": m.residual,
                "profile": a.profile,
                "round": i + (ck["round"] + 1 if ck else 0),
            },
            a.out / "last.pt",
            a.profile,
        )


def main():
    a = parse()
    torch.manual_seed(a.seed)
    if a.device == "cpu":
        torch.set_num_threads(2)
    lab = None
    a.profile = resolve(a)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=True)
        if ck.get("profile", a.profile) != a.profile:
            raise ValueError("模型内置配置冲突")
        if a.residual and not ck.get("residual", False):
            raise ValueError("普通策略不能直接作为残差策略恢复")
        a.residual = ck.get("residual", False)
        a.width = ck["width"]
    if a.backend == "mj" and a.mode in LIVE:
        import mujoco

        a.mujoco_version = mujoco.__version__
    if a.residual and not a.profile.startswith("mj-pd"):
        raise ValueError("残差控制器仅限 MuJoCo 数据")
    if a.mode in LIVE and a.backend == "isaac":
        from .lab import Lab, assets

        assets()
    a.out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        vars(a),
        torch=str(torch.__version__),
        baseline="732281f1ec607b3d08b48fa4512d6b4b6f8e1706",
    )
    meta.pop("ref")
    for key in ("teacher", "data", "resume", "reference"):
        path = getattr(a, key)
        if path:
            meta[key + "_sha256"] = fingerprint(path)
    (a.out / "config.json").write_text(json.dumps(meta, default=str, indent=2))
    print("实验目录", a.out)
    if a.mode in LIVE:
        if a.backend == "mj":
            from .mj import MacLab

            lab = MacLab(a)
        else:
            lab = Lab(a)
    try:
        run(a, lab)
    finally:
        if lab:
            lab.close()


if __name__ == "__main__":
    main()
