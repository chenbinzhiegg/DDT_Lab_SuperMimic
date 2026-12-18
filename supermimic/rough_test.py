"""独立地形评估。基线每条路只跑一次，所有策略共用同一组路面。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .challenge import EGG, simulate, terrain
from .rough import Actor, fingerprint, policy


def layout(seed, h):
    rng = np.random.default_rng(seed)
    road = []
    for name, (x,y,_), (dx,dy,_), color in terrain("rough",h):
        i = int(name.split("_")[1])
        # 两侧独立的随机起伏，保留进出路段的低边缘。
        shape = np.array([.25,.5,.75,.85,.6,.35,.45,.75,.82,.62,.45,.24])
        z = h*np.clip(shape[i]+rng.uniform(-.13,.13),.08,1.)/2
        road.append((name,(x,y,z),(dx,dy,z),color))
    return road


def zero(s):
    return 0.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    controllers = {"zero":zero, "active":None}
    hashes = {}
    for path in args.models:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        key = str(ck["seed"])
        if ck["urdf"] != EGG or key in controllers:
            raise ValueError("模型资产不符或种子重复")
        actor = Actor()
        actor.load_state_dict(ck["actor"])
        controllers[key] = policy(actor)
        hashes[key] = fingerprint(path)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"models.json").write_text(json.dumps(hashes,indent=2))
    for seed in range(701,707):
        h = .055 if seed%2 else .065
        road = layout(seed,h)
        for name, fn in controllers.items():
            r = simulate("rough",h,args.out/f"{seed}-{name}",correction=fn,layout=road)
            print(seed, name, r["passed"], r["failures"], round(r["lane_rms_roll_deg"],3),flush=True)


if __name__ == "__main__":
    main()
