"""D1H 六关节目标跟踪。示范逆动力学初始化 + 可微世界模型内的闭环优化。"""
import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn

from .challenge import EGG, HEIGHT, asset, build, fingerprint, reset, simulate, state, terrain, wheels
from .core import mlp, update
from .mj import HOME, LEGS

TASKS = ("high", "double", "duck")
SCALE = torch.tensor([.3,.2,.3, 1.,1.,1., .08,.08,.04,.05] + [.06]*6 + [2.]*6 + [5.,5.])
CENTER = torch.tensor([0.]*8+[-1.,.45]+HOME[LEGS].tolist()+[0.]*8)
REF_SCALE = torch.tensor([1.]*3+[3.]*3+[.2,.2,.2,.2]+[.4]*6+[10.]*6+[20.,20.])


def context(ref):
    x = (ref-CENTER)/REF_SCALE
    return torch.cat([x[...,:-1,:], x[...,1:,:]], dim=-1)


class Tracker(nn.Module):
    def __init__(self):
        super().__init__()
        # 共享逆动力学网络只接收连续两帧参考状态，不读取示范控制。
        self.inverse = nn.Sequential(nn.Linear(48,256),nn.Tanh(),nn.Linear(256,6))
        self.feedback = mlp(72,64,6)
        nn.init.zeros_(self.feedback[-1].weight)
        nn.init.zeros_(self.feedback[-1].bias)

    @torch.no_grad()
    def initialize(self, ref, targets):
        # 固定非线性特征，用岭回归拟合读出层。三项任务共同拟合。
        features = self.inverse[:2](context(ref)).flatten(0,1).double()
        X = torch.cat([features, torch.ones_like(features[:,:1])],1)
        y = targets.flatten(0,1).double()
        W = torch.linalg.solve(X.T@X + 1e-6*torch.eye(X.size(1)), X.T@y)
        self.inverse[-1].weight.copy_(W[:-1].T)
        self.inverse[-1].bias.copy_(W[-1])
        self.inverse.requires_grad_(False)

    def correction(self, err, ctx):
        x = torch.cat([err.clamp(-4,4),ctx],-1)
        center = torch.cat([torch.zeros_like(err),ctx],-1)
        return 2.*(self.feedback(x)-self.feedback(center)).tanh()

    def forward(self, err, ctx, gain=1.):
        return self.inverse(ctx) + .03*gain*self.correction(err,ctx)


def demos(root):
    refs, targets = [], []
    for task in TASKS:
        folder = root/task
        meta = json.loads((folder/"result.json").read_text())
        if meta["task"] != task or meta["urdf"] != EGG or not meta["passed"] or meta["controller"] != "active":
            raise ValueError(f"请检查示范来源 {task}")
        with np.load(folder/"reference.npz") as f:
            refs.append(f["state"])
            targets.append(f["control"][:,LEGS])
    return torch.tensor(np.stack(refs),dtype=torch.float32), torch.tensor(np.stack(targets),dtype=torch.float32)


def controller(actor, ref, warm=False, threshold=.1):
    ctx = context(ref)
    @torch.no_grad()
    def neural(i, s):
        if warm:
            return actor.inverse(ctx[i]).numpy()
        err = (torch.as_tensor(s,dtype=torch.float32)-ref[i])/SCALE
        # 部署时对微小误差平滑减弱反馈，不改变目标姿态或碰撞判据。
        strength = err.square().sum()
        gain = strength/(strength+threshold**2) if threshold else 1.
        return actor(err,ctx[i],gain).numpy()
    neural.threshold = None if warm else threshold
    neural.__name__ = "inverse" if warm else "six"
    return neural


class World(nn.Module):
    """近参考轨迹的局部模型。轮速控制器包含在环境里。"""
    def __init__(self):
        super().__init__()
        self.net = mlp(78,128,24)

    def forward(self, err, u, ctx):
        z = torch.cat([err,u],-1)
        base = self.net(torch.cat([torch.zeros_like(z),ctx],-1))
        return err + self.net(torch.cat([z,ctx],-1)) - base


def restore(m,d,q,s):
    mj.mj_resetData(m,d)
    d.qpos[:] = q
    mj.mj_forward(m,d)
    d.qvel[:3] = d.xmat[1].reshape(3,3) @ s[:3]
    d.qvel[3:6] = s[3:6]
    d.qvel[6:] = s[[16,17,18,22,19,20,21,23]]


@torch.no_grad()
def collect(root, actor, refs, count, rng):
    # 从示范中的随机初态开始，每段独立运行 10 个控制步。
    blocks = []
    for j,task in enumerate(TASKS):
        with np.load(root/task/"reference.npz") as f:
            poses = f["qpos"]
        ref = refs[j]
        ctx = context(ref)
        feed = actor.inverse(ctx).numpy()
        m = build(obstacles=terrain(task,HEIGHT[task]),egg=True)
        d = mj.MjData(m)
        for _ in range(count):
            start = int(rng.integers(60,240))
            restore(m,d,poses[start],ref[start].numpy())
            d.qvel[3:6] += rng.normal(0,[.65,.45,.25])
            d.qvel[6:][LEGS] += rng.normal(0,.6,6)
            mj.mj_forward(m,d)
            rows = []
            for i in range(start,start+10):
                s = state(d)
                err = (torch.tensor(s,dtype=torch.float32)-ref[i])/SCALE
                noise = rng.normal(0,.6,6)
                u = np.clip(actor.correction(err,ctx[i]).numpy()+noise,-2,2)
                d.ctrl[LEGS] = feed[i]+.03*u
                yaw = np.arctan2(d.xmat[1,3],d.xmat[1,0])
                d.ctrl[[3,7]] = wheels(i*.02,s,d.qpos[1],yaw)
                mj.mj_step(m,d,nstep=10)
                mj.mj_forward(m,d)
                nxt = (torch.tensor(state(d),dtype=torch.float32)-ref[i+1])/SCALE
                rows.append(torch.cat([err,torch.tensor(u,dtype=torch.float32),ctx[i],nxt]))
            blocks.append(torch.stack(rows))
    return torch.stack(blocks)


def rollout(world, batch, horizon, actor=None):
    err = batch[:,0,:24]
    errors, actions = [], []
    for t in range(horizon):
        ctx = batch[:,t,30:78]
        u = batch[:,t,24:30] if actor is None else actor.correction(err,ctx)
        err = world(err,u,ctx)
        errors.append(err)
        actions.append(u)
    return torch.stack(errors,1),torch.stack(actions,1)


def objective(errors, actions):
    e = errors.square()
    return (e[...,6:8].mean() + .18*e[...,3:6].mean() + .15*e[...,:3].mean()
            + .12*e[...,9].mean() + .08*e[...,10:16].mean() + .035*actions.square().mean())


@torch.no_grad()
def check(world, val):
    pred,_ = rollout(world,val,10)
    y = val[:,:,78:]
    def scores(x):
        return (x-y).abs().mean((0,2))[[0,4,7,9]].tolist()
    return dict(mae=scores(pred),hold=scores(val[:,0:1,:24]))


def train(root, out, seed):
    torch.manual_seed(seed)
    start = time.monotonic()
    rng = np.random.default_rng(seed)
    refs, targets = demos(root)
    actor, world = Tracker(), World()
    actor.initialize(refs,targets)
    wopt = torch.optim.Adam(world.parameters(),lr=.002)
    aopt = torch.optim.Adam(actor.feedback.parameters(),lr=.001)
    val = collect(root,actor,refs,20,np.random.default_rng(seed+10000))
    blocks = []
    for epoch in range(2):
        blocks.append(collect(root,actor,refs,120,rng))
        data = torch.cat(blocks)
        for i in range(650):
            h = 1 if i < 250 else 5
            b = data[torch.randint(len(data),(96,))]
            idx = torch.randint(11-h,(96,1))+torch.arange(h)
            b = b[torch.arange(96)[:,None],idx]
            pred,_ = rollout(world,b,h)
            loss = (pred-b[:,:,78:]).square().mean()
            update(loss,world,wopt)
        stats = check(world,val)
        world.requires_grad_(False)
        for _ in range(180):
            b = data[torch.randint(len(data),(96,))]
            cost = objective(*rollout(world,b,8,actor))
            grad = update(cost,actor.feedback,aopt)
        world.requires_grad_(True)
        stats.update(round=epoch,segments=len(data),grad=grad,cost=cost.item(),
                     seconds=time.monotonic()-start)
        print(stats,flush=True)
        with (out/"metrics.jsonl").open("a") as f:
            print(json.dumps(stats,allow_nan=False),file=f)
        torch.save(dict(actor=actor.state_dict(), world=world.state_dict(), refs=refs,
                        seed=seed, epoch=epoch, urdf=EGG, tasks=list(TASKS),
                        opts=[wopt.state_dict(),aopt.state_dict()]),out/f"round{epoch}.pt")


def load(path):
    ck = torch.load(path,map_location="cpu",weights_only=True)
    if ck["urdf"] != fingerprint(asset()) or ck["tasks"] != list(TASKS):
        raise ValueError("资产或任务不一致")
    actor = Tracker()
    actor.load_state_dict(ck["actor"])
    return actor.eval(),ck["refs"]


def evaluate(path,out):
    actor, refs = load(path)
    for i, task in enumerate(TASKS):
        for warm in [True,False]:
            label = "inverse" if warm else "six"
            r = simulate(task,HEIGHT[task],out/f"{label}-{task}",legs=controller(actor,refs[i],warm))
            print(task,label,r["passed"],r["failures"],round(r["peak_y_m"],4),
                  round(r["peak_wheel_rad_s"],2),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demos",type=Path)
    group.add_argument("--evaluate",type=Path)
    parser.add_argument("--seed",type=int,default=42)
    a = parser.parse_args()
    if fingerprint(asset()) != EGG:
        raise ValueError("需要 EGG URDF")
    torch.set_num_threads(2)
    a.out.mkdir(parents=True,exist_ok=False)
    config = dict(urdf=EGG,mujoco=mj.__version__,torch=str(torch.__version__))
    if a.demos:
        config.update(seed=a.seed, demos={k:fingerprint(a.demos/k/"reference.npz") for k in TASKS})
        train(a.demos,a.out,a.seed)
    path = a.evaluate or a.out/"round1.pt"
    config["checkpoint"] = fingerprint(path)
    (a.out/"config.json").write_text(json.dumps(config,indent=2))
    evaluate(path,a.out)


if __name__ == "__main__":
    main()
