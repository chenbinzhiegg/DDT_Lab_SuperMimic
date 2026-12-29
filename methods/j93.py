"""J93. Learn launch differential velocity with J92-C landing held fixed."""
import argparse
import json
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from methods.j92 import Actor, H, K, gae, mlp, pack, sample, update
from methods.landing import control, model, reset, simulate, state
from supermimic.profile import model_dir, verify

FIRST = 39
NOISE = np.array([0.]*3+[.2]*3+[.05]*3+[.02]+[.01]*6+[1.5]*8)
# Common feedback and differential feedforward before wheel speed clipping.
DIFF = np.array([0.]*3+[-5.]*6+[32.]*4+[36.]*2+[0.]*15+[-10.]*2)
GAIN = np.array([0.]*3+[2.]*6+[3.]*4+[6.]*2+[0.]*17)


def landing(path):
    saved = torch.load(path,map_location='cpu',weights_only=True)
    if saved['stage']!='C' or not saved['soft'] or not saved['blend']:
        raise ValueError('Requires a compliant J92-C checkpoint')
    a = Actor(True,saved.get('steer',False))
    a.load_state_dict(saved['actor'])
    return a.eval().requires_grad_(False)


def features(d,s):
    return np.array([np.arctan2(d.xmat[1,3],d.xmat[1,0])*5,s[5],s[0]*5,
                     s[6]*10,s[4],s[7]*10,s[3],s[22]/5,s[23]/5,
                     (s[9]-.45)*10,s[2]],dtype=np.float32)


class Launch(nn.Module):
    def __init__(self,ref):
        super().__init__()
        self.register_buffer('ref',ref)
        self.register_buffer('diff',torch.tensor(DIFF,dtype=torch.float))
        self.register_buffer('gain',torch.tensor(GAIN,dtype=torch.float))
        # Ten future reference frames plus phase. Fixed goal: +90 degrees.
        indexes = (torch.arange(H+1)[:,None]+torch.arange(1,11)).clamp_max(H)
        self.register_buffer('goals',torch.cat([ref[indexes][:,:,:2].flatten(1),
                                               torch.eye(H+1)],1))
        self.encoder = mlp(53,64,32)
        self.decoder = mlp(142,96,1)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self,hist,t):
        z = self.encoder(self.goals[t]).tanh()
        return self.decoder(torch.cat([hist.flatten(-2),z],-1)).tanh().squeeze(-1)


class Driver:
    def __init__(self,actor=None,rng=None,reference=None,brake=False,boost=False):
        self.actor,self.rng = actor,rng
        self.history = []
        self.reference = reference
        self.brake = brake or boost
        self.boost = boost

    def __call__(self,i,d,s,a):
        if 30<=i<50:
            b = .30*min(1,(i-30)/17)
            a[[1,5]],a[[2,6]] = .8+b/2,-1.5-b
        if 71<=i<74:
            a[[3,7]] = np.clip(a[[3,7]]+[5.,-5.],-30,30)
        if self.brake and 71<=i<109:
            # Hand-tuned braking, release and low-gain heading correction.
            yaw = np.arctan2(d.xmat[1,3],d.xmat[1,0])
            amplitude = 17. if self.boost else 9.
            delta = (-amplitude if i<74 else .6*amplitude if i<79 else
                     np.clip(8*(np.deg2rad(92)-yaw)+.45,-3,3))
            a[[3,7]] = np.clip(a[[3,7]]+[-delta,delta],-30,30)
        if not FIRST<=i<54:
            return
        t = i-FIRST
        self.history.append(features(d,s))
        if i<42:
            return
        u = 0.
        if self.actor is not None:
            h = torch.from_numpy(np.stack((self.history[:1]*9+self.history)[-10:]))
            u = self.actor(h,t).item()
        if self.rng is not None:
            u = np.clip(u+self.rng.normal(0,.18),-1,1)
        v = 100*(s[6]+.01)+12*s[4]+55*s[0]+.5*(1/.087-55)
        if self.reference is not None:
            # J93-B deployment ablation. Anchor common speed only during launch.
            x = self.reference[t]
            nominal = 10*x[3]+1+12*x[4]+11*x[2]+.5*(1/.087-55)
            v = nominal+.2*(v-nominal)
        w = DIFF[t]+GAIN[t]*u+float(self.boost and i>=52)
        a[[3,7]] = np.clip([v-w,v+w],-30,30)


@torch.no_grad()
def collect(m,actor=None,rng=None):
    mu = 1. if rng is None else rng.uniform(.9,1.1)
    noisy = rng is not None and rng.random()<.5
    m.geom_friction[:,0] = mu
    d = mj.MjData(m)
    reset(m,d)
    driver = Driver(actor,rng)
    xs,us,ds = [],[],[]
    for i in range(FIRST+H):
        s = state(d)
        if i>=FIRST:
            xs.append(features(d,s))
        if noisy:
            s = s+rng.uniform(-1,1,24)*NOISE
        a = control(i,s,'C')
        driver(i,d,s,a)
        d.ctrl[:] = a
        mj.mj_step(m,d,nstep=10)
        mj.mj_forward(m,d)
        if i>=FIRST:
            us.append(a[[3,7]]/10)
            ds.append(float(d.xmat[1,8]<.7 or d.qpos[2]<.25))
            if ds[-1]:
                raise RuntimeError('Early termination during takeoff')
    xs.append(features(d,state(d)))
    return torch.from_numpy(np.stack(xs)),torch.tensor(np.stack(us),dtype=torch.float),torch.tensor(ds),[float(mu)]


def predict(world,actor,x,u,ctx,t):
    err = x-actor.ref[t]
    inp = torch.cat([err,u,ctx-1,actor.goals[t,20:]],1)
    out = world(inp)
    return actor.ref[t+1]+.85*err+out[:,:11],out[:,11]


def fit(world,actor,opt,data):
    hist,t,ctx,u,d,target = sample(data,256,K)
    x = hist[:,-1]
    loss = 0
    for j in range(K):
        x,logit = predict(world,actor,x,u[:,j],ctx,t+j)
        loss += F.mse_loss(x,target[:,j])+F.binary_cross_entropy_with_logits(logit,d[:,j])
    update(loss/K,world,opt)
    return loss.item()/K


def improve(world,actor,critic,ao,co,data):
    hist,t,ctx,*_ = sample(data,64,H)
    world.requires_grad_(False)
    critic.requires_grad_(False)
    rewards,discounts,inputs = [],[],[]
    survival,total = 1.,0.
    for j in range(H):
        x = hist[:,-1]
        inputs.append(torch.cat([x,actor.goals[t],ctx],1))
        noisy = hist+.012*torch.randn_like(hist)
        act = actor(noisy,t)
        w = actor.diff[t]+actor.gain[t]*act
        v = 10*x[:,3]+1+12*x[:,4]+11*x[:,2]+(t<15)*(.5*(1/.087-55))
        u = torch.stack([v-w,v+w],1).clamp(-30,30)/10
        y,logit = predict(world,actor,x,u,ctx,t)
        if j==14:
            launch_yaw = y[:,0]
        # Track the launch heading, then accumulate 90 degrees over the flight.
        r = -.025*act.square()-.05*(y[:,2:7]-actor.ref[t+1,2:7]).square().mean(1)
        if j<=14:
            r = r-6*F.relu(y[:,0].abs()-.77).square()
        if j==14:
            r = r-4*(launch_yaw-.57).square()
        if j>14:
            target = (j-14)*np.deg2rad(90)*5/18
            r = r-2*(y[:,0]-launch_yaw-target).square()
        g = .99*torch.sigmoid(-logit)
        total = total+survival*r
        survival = survival*g
        rewards.append(r.detach())
        discounts.append(g.detach())
        hist = torch.cat([hist[:,1:],y[:,None]],1)
        t = t+1
    inputs.append(torch.cat([y,actor.goals[t],ctx],1))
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
    features_batch = torch.cat(inputs[:-1]).detach()
    for _ in range(5):
        for b in torch.randperm(len(features_batch)).chunk(4):
            update(F.mse_loss(critic(features_batch[b]).flatten(),targets[b]),critic,co)
    return dict(grad=float(norm),imagined=-loss.item())


def train(out,base,seed,iterations):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = model(True)
    frozen = landing(base)
    actor = Launch(collect(m)[0])
    world,critic = mlp(47,128,12),mlp(65,96,1)
    with torch.no_grad():
        world[-1].bias[-1] = -5
    ao = torch.optim.Adam(actor.parameters(),.0002,betas=(.9,.95))
    wo = torch.optim.Adam(world.parameters(),.001)
    co = torch.optim.Adam(critic.parameters(),.0002)
    replay = deque(maxlen=100)
    out.mkdir(parents=True,exist_ok=False)
    for it in range(1,iterations+1):
        for _ in range(4):
            replay.append(collect(m,actor,rng))
        data = pack(replay)
        for _ in range(15 if it<=10 else 4):
            wm = fit(world,actor,wo,data)
        stats = dict(it=it,wm=wm)
        if it>10:
            stats.update(improve(world,actor,critic,ao,co,data))
        if it%10==0 or it==iterations:
            stats.update(simulate(m,'C',frozen,soft=True,blend=True,launch=Driver(actor))[0])
            torch.save(dict(actor=actor.state_dict(),world=world.state_dict(),critic=critic.state_dict(),
                            landing=frozen.state_dict(),seed=seed,it=it),out/f'{it}.pt')
            print(stats,flush=True)
        with (out/'metrics.jsonl').open('a') as f:
            print(json.dumps(stats,allow_nan=False),file=f)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--base',type=Path,default=Path('experiments/J92C-44/95.pt'))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--iterations',type=int,default=120)
    verify(model_dir())
    train(**vars(p.parse_args()))
