"""EGG 崎岖路短时可微推演。仅学习左右腿差动屈膝，不用示范动作作标签。"""
import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn

from .challenge import EGG, asset, build, fingerprint, reset, rough_control, simulate, state, terrain
from .core import mlp, update
from .profile import CFG

# 角度代理、横滚角速度、两膝角差与角速度差。正差表示左膝更弯。
SCALE = np.array([.06, .7, .09, 1.2])
TEST = (.035, .045, .055, CFG["heights"]["rough"])


def observe(s):
    return np.array([-s[7], s[3], (s[15]-s[12])/2, (s[21]-s[18])/2]) / SCALE


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        # 左右镜像时输出反号。零初始化末层，初始差动为零。
        self.net = nn.Sequential(nn.Linear(2, 16, bias=False), nn.Tanh(),
                                 nn.Linear(16, 1, bias=False), nn.Tanh())
        nn.init.zeros_(self.net[2].weight)

    def forward(self, x):
        return self.net(x[..., :2])


def policy(actor):
    @torch.no_grad()
    def learned(s):
        return .18 * actor(torch.tensor(observe(s), dtype=torch.float32)).item()
    return learned


def collect(rng, actor, count):
    # 每个试验单独切片，绝不跨重置。只拟合站姿完全展开后的段落。
    chunks = []
    infer = policy(actor)
    for _ in range(count):
        h = rng.uniform(.025, .068)
        m = build(obstacles=terrain("rough", h), egg=True)
        d = mj.MjData(m)
        reset(m, d)
        d.qpos[2] = CFG["initial_z"]
        mj.mj_forward(m, d)
        rows = []
        noise = 0.
        for i in range(215):
            if i % 4 == 0:
                noise = rng.uniform(-.085, .085)
            s = state(d)
            delta = np.clip(infer(s)+noise, -.18, .18)
            yaw = np.arctan2(d.xmat[1,3], d.xmat[1,0])
            d.ctrl[:] = rough_control(i*.02, s, "rough", d.qpos[1], yaw, lambda _: delta)
            mj.mj_step(m, d, nstep=10)
            mj.mj_forward(m, d)
            if d.xmat[1,8] < .7 or d.qpos[2] < .24:
                break
            if i >= 80:
                rows.append([*observe(s), delta/.18, *observe(state(d))])
        if len(rows) >= 10:
            chunks.append(torch.tensor(rows, dtype=torch.float32).unfold(0,10,1).transpose(1,2))
    if not chunks:
        raise RuntimeError("没有有效连续窗口")
    return torch.cat(chunks)


def rollout(world, batch, actor=None, horizon=8):
    x = batch[:,0,:4]
    xs, actions = [], []
    for t in range(horizon):
        u = batch[:,t,4:5] if actor is None else actor(x)
        x = x + world(torch.cat((x,u),-1))
        xs.append(x)
        actions.append(u)
    return torch.stack(xs,1), torch.stack(actions,1)


def objective(xs, u):
    # 模型内追踪水平姿态，兼顾横滚角速度和关节运动。
    return (xs[...,0].square() + .03*xs[...,1].square()
            + .01*xs[...,3].square() + .06*u[...,0].square()).mean()


def evaluate(world, val):
    with torch.no_grad():
        pred, _ = rollout(world, val, horizon=10)
        target = val[:,:,5]
        def error(x):
            return ((x-target).abs().mean(0)*float(np.degrees(SCALE[0])))[[0,4,7,9]].tolist()
        return dict(mae=error(pred[:,:,0]), hold=error(val[:,0:1,0]))


def train(out, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    start = time.monotonic()
    actor = Actor()
    world = mlp(5, 64, 4)
    opt = torch.optim.Adam(world.parameters(), lr=.003)
    pi = torch.optim.Adam(actor.parameters(), lr=.002)
    val = collect(np.random.default_rng(seed+10000), actor, 3)
    blocks = []
    for epoch in range(2):
        blocks.append(collect(rng, actor, 10))
        train_data = torch.cat(blocks)
        def sample():
            return train_data[torch.randint(len(train_data), (128,))]
        for i in range(500):
            b = sample()
            h = 1 if i < 150 else 5
            pred, _ = rollout(world,b,horizon=h)
            loss = (pred-b[:,:h,5:]).square().mean()
            update(loss,world,opt)
        stats = evaluate(world,val)
        world.requires_grad_(False)
        for i in range(120):
            pred, u = rollout(world,sample(),actor)
            cost = objective(pred,u)
            grad = update(cost,actor,pi)
        world.requires_grad_(True)
        stats.update(epoch=epoch, windows=len(train_data), seconds=time.monotonic()-start,
                     cost=cost.item(), grad=grad, seed=seed)
        print(json.dumps(stats, allow_nan=False),flush=True)
        with (out/"train.jsonl").open("a") as f:
            print(json.dumps(stats),file=f)
        torch.save(dict(world=world.state_dict(), actor=actor.state_dict(), seed=seed,
                        epoch=epoch, urdf=EGG, optim=[opt.state_dict(),pi.state_dict()]),
                   out/f"round{epoch}.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--resume",type=Path,help="仅加载策略到仿真器评估")
    a = parser.parse_args()
    if fingerprint(asset()) != EGG:
        raise ValueError("需使用 EGG 模型")
    torch.set_num_threads(2)
    a.out.mkdir(parents=True,exist_ok=False)
    if not a.resume:
        train(a.out,a.seed)
    path = a.resume or a.out/"round1.pt"
    ck = torch.load(path,map_location="cpu",weights_only=True)
    if ck["urdf"] != EGG:
        raise ValueError("资产不匹配")
    actor = Actor()
    actor.load_state_dict(ck["actor"])
    (a.out/"config.json").write_text(json.dumps(dict(seed=ck["seed"],mujoco=mj.__version__,
        torch=str(torch.__version__), urdf=EGG, checkpoint=fingerprint(path), heights=TEST),indent=2))
    def zero(s):
        return 0.
    for height in TEST:
        for name, fn in [("zero",zero), ("active",None), ("learned",policy(actor))]:
            r = simulate("rough",height,a.out/f"{name}-{round(height*1000)}",correction=fn)
            print(name,height,r["passed"],r["failures"],round(r["peak_roll_deg"],3),
                  round(r["lane_rms_roll_deg"],3),round(r["peak_y_m"],3),flush=True)


if __name__ == "__main__":
    main()
