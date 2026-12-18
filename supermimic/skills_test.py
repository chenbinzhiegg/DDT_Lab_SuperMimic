"""同一角速度扰动成对比较逆动力学初始化与世界模型反馈。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .challenge import terrain
from .skills import HEIGHT, SCALE, TASKS, controller, fingerprint, load, simulate

TIMES = {"high": (108,124,138,153), "double": (119,149,191,218), "duck": (88,113,151,184)}


def evaluate(model,out,threshold=.1):
    actor, refs = load(model)
    out.mkdir(parents=True,exist_ok=False)
    (out/"model.sha256").write_text(fingerprint(model))
    for j,task in enumerate(TASKS):
        for tick in TIMES[task]:
            for sign in (-1,1):
                kick = (tick,sign*.75,sign*.25,0.)
                for warm in (True,False):
                    legs = controller(actor,refs[j],warm,threshold)
                    folder = out/f"{task}-{tick}-{sign}-{legs.__name__}"
                    result = simulate(task,HEIGHT[task],folder,legs=legs,kick=kick)
                    with np.load(folder/"reference.npz") as f:
                        err = (f["state"]-refs[j].numpy())/SCALE.numpy()
                        # 角速度脉冲后20个采样点，不含注入帧。
                        e = err[tick+1:tick+21]
                        roll = np.degrees(.08*e[:,7])
                        metrics = dict(task=task, controller=legs.__name__, kick=kick,
                                       passed=result["passed"], failures=result["failures"],
                                       tracking_mae=float(abs(e).mean()),
                                       roll_proxy_rms=float(np.sqrt(np.mean(roll**2))))
                    with (out/"results.jsonl").open("a") as file:
                        print(json.dumps(metrics,allow_nan=False),file=file)
        print(task,flush=True)


def geometry_test(model, out):
    """测试未训练的高度与位置。不给网络重排参考时间轴。"""
    actor, refs = load(model)
    out.mkdir(parents=True, exist_ok=False)
    (out/"model.sha256").write_text(fingerprint(model))
    for j, task in enumerate(TASKS):
        for dx, dh in ((-.01,0.), (.01,0.), (0.,-.005), (0.,.005)):
            h = HEIGHT[task] + dh
            layout = [(name, (x+dx,y,z), size, color)
                      for name,(x,y,z),size,color in terrain(task,h)]
            folder = out/f"{task}-{dx}-{dh}"
            r = simulate(task,h,folder,legs=controller(actor,refs[j]),layout=layout)
            print(task,dx,dh,r["passed"],r["failures"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--threshold",type=float,default=.1)
    parser.add_argument("--geometry",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.geometry:
        geometry_test(args.model,args.out)
    else:
        evaluate(args.model,args.out,args.threshold)
