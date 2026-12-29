"""SuperMimic-style short-horizon landing policy, equations 1-3."""
import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from methods.jump90 import K,H,gae,mlp,pack,sample,update
from methods.landing import LENGTH,model,simulate
from supermimic.profile import verify,model_dir


class Actor(nn.Module):
    def __init__(self,turn=False,steer=False):
        super().__init__()
        # Future goals specify body height, support and rest, never knee angles.
        t = torch.arange(LENGTH+11).float()
        goal = torch.stack([((t-6)/22).clamp(0,1)-1,(t>=5).float(),t/LENGTH],1)
        self.register_buffer('goal',goal[torch.arange(LENGTH+1)[:,None]+torch.arange(1,11)].flatten(1))
        self.encoder = mlp(30,64,32)
        self.turn = turn
        self.decoder = mlp(152+10*turn,96,1+turn)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        self.steer = steer
        if steer:
            self.requires_grad_(False)
            self.brake = mlp(162,64,1)
            nn.init.zeros_(self.brake[-1].weight)
            nn.init.zeros_(self.brake[-1].bias)

    def forward(self,hist,t):
        z = self.encoder(self.goal[t]).tanh()
        features = torch.cat([hist.flatten(-2),z],-1)
        u = self.decoder(features).tanh()
        if self.steer:
            return torch.cat([u[...,:1],self.brake(features).tanh()],-1)
        return u


def predict(world,x,u,ctx,t):
    y = world(torch.cat([x,u,ctx,t[:,None]/LENGTH],1))
    return torch.cat([y[:,:9],u[:,:1],y[:,9:-1]],1),y[:,-1]


def fit(world,opt,data):
    hist,t,ctx,us,ds,target = sample(data,384,K)
    x = hist[:,-1]
    loss = 0
    for j in range(K):
        x,d = predict(world,x,us[:,j],ctx,t+j)
        loss += F.mse_loss(x,target[:,j])+F.binary_cross_entropy_with_logits(d,ds[:,j])
    update(loss/K,world,opt)
    return loss.item()/K


def improve(world,actor,critic,ao,co,data):
    hist,t,ctx,*_ = sample(data,64,H)
    t[:32] = 0
    # When reseeding the first frame, retain the matching friction context.
    idx = torch.randint(len(data[0]),(32,))
    hist[:32] = data[0][idx,0,None]
    ctx[:32] = data[-1][idx]
    world.requires_grad_(False)
    critic.requires_grad_(False)
    inputs,rewards,discounts = [],[],[]
    total,survival = 0.,1.
    for j in range(H+1):
        x = hist[:,-1]
        inputs.append(torch.cat([x,actor.goal[t],ctx],1))
        if j==H:
            break
        u = actor(hist+.005*torch.randn_like(hist),t)
        y,d = predict(world,x,u,ctx,t)
        t = t+1
        # Penalize unloading, peak load, rebound, jerk and final posture error.
        r = (1. - 2*y[:,10].square() - 1.6*(t>=6)*(1-y[:,11]).square()
             - 1.2*y[:,1].relu().square() - .3*y[:,2].square()
             - .5*(u[:,0]-x[:,9]).square() - .15*y[:,5].square()
             - .25*(y[:,0]-actor.goal[t,0]).square() - .8*(t>21)*u[:,0].square())
        if actor.turn:
            r = r - 2*y[:,12].square() - .15*u[:,1].square() - .3*y[:,8].square()
        g = .99*torch.sigmoid(-d)
        total = total+survival*r
        survival = survival*g
        rewards.append(r.detach())
        discounts.append(g.detach())
        hist = torch.cat([hist[:,1:],y[:,None]],1)
    values = critic(torch.stack(inputs)).squeeze(-1)
    targets = gae(rewards,discounts,values.detach())
    loss = -(total+survival*values[-1]).mean()
    ao.zero_grad()
    loss.backward()
    norm = nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
    nn.utils.clip_grad_value_(actor.parameters(),.1)
    ao.step()
    world.requires_grad_(True)
    critic.requires_grad_(True)
    features = torch.cat(inputs[:-1]).detach()
    for _ in range(5):
        for batch in torch.randperm(len(features)).chunk(4):
            update(F.mse_loss(critic(features[batch]).flatten(),targets[batch]),critic,co)
    return dict(grad=float(norm),imagined=-loss.item())


def train(stage,seed,out,iterations,resume=None,soft=False,blend=False,steer=False):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = model(True)
    turn = stage=='C'
    actor,world,critic = Actor(turn,steer),mlp(15+2*turn,128,12+turn),mlp(43+turn,96,1)
    with torch.no_grad():
        world[-1].bias[-1] = -5.
    if resume:
        saved = torch.load(resume,map_location='cpu',weights_only=True)
        if turn and saved['stage']!='C':
            # Preserve the B actor exactly when adding heading and steering.
            weights = saved['actor']
            w = weights['decoder.0.weight']
            weights['decoder.0.weight'] = torch.cat([
                F.pad(w[:,:120].reshape(96,10,12),(0,1)).flatten(1),w[:,120:]],1)
            weights['decoder.4.weight'] = F.pad(weights['decoder.4.weight'],(0,0,0,1))
            weights['decoder.4.bias'] = F.pad(weights['decoder.4.bias'],(0,1))
            if steer:
                weights.update({k:v for k,v in actor.state_dict().items() if k.startswith('brake.')})
            actor.load_state_dict(weights)
        else:
            actor.load_state_dict(saved['actor'])
            world.load_state_dict(saved['world'])
    ao = torch.optim.Adam(actor.parameters(),2e-4,betas=(.9,.95))
    wo = torch.optim.Adam(world.parameters(),.001)
    co = torch.optim.Adam(critic.parameters(),.0002)
    replay = deque(maxlen=80)
    out.mkdir(parents=True,exist_ok=False)
    (out/'plan.json').write_text(json.dumps(dict(stage=stage,seed=seed,iterations=iterations,
                                                resume=str(resume),steer=steer,soft=soft,blend=blend)))
    print('baseline',simulate(m,stage,soft=soft,blend=blend)[0],flush=True)
    for it in range(1,iterations+1):
        for _ in range(3):
            row = simulate(m,stage,actor,rng.uniform(.9,1.1),rng.uniform(-.06,.06),rng,soft)
            if len(row[1])>=H:
                replay.append(row)
        data = pack(replay)
        for _ in range(12 if it<=10 else 3):
            wm = fit(world,wo,data)
        stats = dict(it=it,wm=wm)
        if it>10:
            stats.update(improve(world,actor,critic,ao,co,data))
        if it%5==0 or it==iterations:
            score,poses,trace = simulate(m,stage,actor,soft=soft,blend=blend)
            stats.update(score)
            torch.save(dict(actor=actor.state_dict(),world=world.state_dict(),
                            critic=critic.state_dict(),stage=stage,seed=seed,it=it,steer=steer,soft=soft,blend=blend),out/f'{it}.pt')
            np.save(out/f'{it}.npy',poses)
            np.save(out/f'trace{it}.npy',trace)
            print(stats,flush=True)
        with (out/'metrics.jsonl').open('a') as f:
            print(json.dumps(stats,allow_nan=False),file=f)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=list('ABC'))
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--iterations',type=int,default=200)
    p.add_argument('--steer',action='store_true')
    p.add_argument('--blend',action='store_true')
    p.add_argument('--soft',action='store_true')
    p.add_argument('--resume',type=Path)
    args = p.parse_args()
    if args.steer and (args.stage!='C' or not args.resume):
        p.error('--steer requires stage C and a B checkpoint')
    verify(model_dir())
    train(**vars(args))
