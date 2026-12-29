"""Open-loop prediction error on unseen noisy action sequences, from landing onset."""
import argparse

import numpy as np
import torch

from methods.j92 import Actor, H, K, mlp, predict
from methods.landing import model, simulate
from supermimic.profile import model_dir, verify


@torch.no_grad()
def diagnostic(path):
    verify(model_dir())
    torch.set_num_threads(1)
    ckpt = torch.load(path,map_location='cpu',weights_only=True)
    stage = ckpt['stage']
    turn = stage=='C'
    actor = Actor(turn,ckpt.get('steer',False))
    actor.load_state_dict(ckpt['actor'])
    world = mlp(15+2*turn,128,12+turn)
    world.load_state_dict(ckpt['world'])
    m = model(True)
    torch.manual_seed(49200)
    rng = np.random.default_rng(49200)
    rows = [simulate(m,stage,actor,rng.uniform(.9,1.1),rng.uniform(-.06,.06),rng,
                     soft=ckpt.get('soft',False)) for _ in range(32)]
    valid = [r for r in rows if len(r[1])>=H]
    print('valid windows',len(valid),'of',len(rows))
    xs,us,_,ctx = zip(*valid)
    x = torch.stack([s[0] for s in xs])
    for j in range(H):
        u = torch.stack([a[j] for a in us])
        x,_ = predict(world,x,u,torch.tensor(ctx),torch.full((len(valid),),j))
        if j+1 in (1,K,H):
            err = (x-torch.stack([s[j+1] for s in xs])).abs().mean(0)
            print(j+1,dict(z_cm=float(err[0]*10),vz_mps=float(err[1]),
                           load_N=float(err[10]*1000),support=float(err[11]),
                           heading_deg=float(err[12]*180/(5*np.pi)) if turn else None))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('path')
    diagnostic(p.parse_args().path)
