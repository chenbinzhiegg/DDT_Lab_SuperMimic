"""从项目根目录执行 python -m supermimic --help。"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from .core import Agent, Windows, evaluate, improve, split, update
from .lesson import synthetic

LIVE = ("collect", "train", "play")


def parse():
    p = argparse.ArgumentParser(description="D1H 平地速度实验")
    p.add_argument("mode", choices=(*LIVE, "demo", "world", "policy", "eval"))
    for key in ("teacher", "data", "resume", "out"):
        p.add_argument("--"+key, type=Path)
    for k, v in dict(envs=32, steps=64, rounds=5, updates=50, horizon=8,
                     batch=128, width=128, seed=42, replay=8).items():
        p.add_argument("--"+k, type=int, default=v)
    p.add_argument("--noise", type=float, default=.12)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--legacy-flat", action="store_true", help="仅用于复查旧平地 DCMotor 基线")
    p.add_argument("--device")
    a = p.parse_args()
    if min(a.envs, a.steps, a.rounds, a.updates, a.horizon, a.batch, a.width, a.replay) <= 0:
        p.error("训练规模参数须为正整数")
    if a.mode in ("world", "policy", "eval") and not a.data:
        p.error("离线模式需要 --data")
    if a.mode in ("policy", "eval") and not a.resume:
        p.error("请用 --resume 指定已训练的世界模型")
    if a.mode == "play" and bool(a.resume) == bool(a.teacher):
        p.error("play 请指定 --resume 或 --teacher 其中一个")
    if a.teacher and a.mode not in LIVE:
        p.error("--teacher 仅用于 Isaac Lab")
    if a.data and a.mode not in ("world", "policy", "eval"):
        p.error("--data 仅用于离线模式，在线训练用 --resume 加载已有模型")
    a.device = a.device or ("cuda:0" if a.mode in LIVE else "cpu")
    a.out = a.out or Path("experiments")/f"{a.mode}-{time.time_ns()}"
    return a


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def score(d):
    valid = ~d["done"]
    if not valid.any():
        raise RuntimeError("所有环境均已重置，无法评分")
    e = (d["next"][valid][:, [0, 5]]-d["goal"][valid]).abs().mean(0)
    return dict(vx_mae=e[0].item(), yaw_rate_mae=e[1].item(),
                term_per_1000=1000*d["term"].float().mean().item())


def run(a, lab):
    start = time.monotonic()
    def log(**row):
        row["elapsed_s"] = round(time.monotonic()-start, 3)
        if a.device.startswith("cuda"):
            row["torch_peak_mib"] = torch.cuda.max_memory_allocated(a.device)//2**20
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (a.out/"metrics.jsonl").open("a") as f:
            print(line, file=f)

    ck = torch.load(a.resume, map_location="cpu", weights_only=True) if a.resume else None
    m = Agent(ck["width"] if ck else a.width).to(a.device)
    opts = [torch.optim.Adam(net.parameters(), lr=lr) for net, lr in
            zip((m.world, m.actor, m.critic), (.001, .0003, .001))]
    if ck:
        m.load_state_dict(ck["model"])
        for opt, state in zip(opts, ck["opts"]):
            opt.load_state_dict(state)
    if a.mode in ("collect", "play"):
        d = lab.collect(m, a.steps, 0 if a.mode == "play" else a.noise, bool(a.teacher))
        if a.mode == "collect":
            save(d, a.out/"data.pt")
        log(**score(d))
        return
    if a.mode == "demo":
        d = synthetic(a.envs, a.steps)
        save(d, a.out/"demo.pt")
    elif not lab:
        d = torch.load(a.data, map_location="cpu", weights_only=True)
    blocks = []
    for i in range(a.rounds):
        stats = {}
        if lab:
            teacher = bool(a.teacher and i == 0)
            blocks.append(lab.collect(m, a.steps, a.noise, teacher))
            blocks = blocks[-a.replay:]
            stats = dict(source="teacher" if teacher else "actor",
                         transitions=(i+1)*a.steps*a.envs, **score(blocks[-1]))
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
                loss = ((pred-y)/m.scale).square().mean()
                update(loss, m.world, opts[0])
            stats["world_loss"] = loss.item()
        if a.mode != "world":
            for _ in range(a.updates):
                s, _, _, g = train.sample(a.batch, a.device)
                stats.update(improve(m, s[:, 0], g[:, 0], a.horizon, *opts[1:]))
        log(round=i, phase="after", **stats, **evaluate(m, val))
        save(dict(model=m.state_dict(), opts=[o.state_dict() for o in opts],
                  width=m.width, round=i+(ck["round"]+1 if ck else 0)), a.out/"last.pt")


def main():
    a = parse()
    torch.manual_seed(a.seed)
    if a.device == "cpu":
        torch.set_num_threads(2)
    lab = None
    if a.mode in LIVE:
        from .lab import Lab, assets
        assets()
    a.out.mkdir(parents=True, exist_ok=False)
    meta = dict(vars(a), torch=str(torch.__version__), baseline="732281f1ec607b3d08b48fa4512d6b4b6f8e1706")
    for key in ("teacher", "data", "resume"):
        path = getattr(a, key)
        if path:
            digest = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1048576), b""):
                    digest.update(chunk)
            meta[key+"_sha256"] = digest.hexdigest()
    (a.out/"config.json").write_text(json.dumps(meta, default=str, indent=2))
    print("实验目录", a.out)
    if a.mode in LIVE:
        lab = Lab(a)
    try:
        run(a, lab)
    finally:
        if lab:
            lab.close()


if __name__ == "__main__":
    main()
