"""J90. D1H local trajectory tracking, SuperMimic equations 1–3."""
from collections import deque
import json

import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.core import SCALE, mlp, update
from supermimic.mj import DT, build, reset, state

N, K, H = 150, 8, 32
STD = np.array(SCALE + [1., 1.])
# Residual setpoints in radians and rad/s above the reference feedback.
GAIN = np.array([.018, .035, .035, 3.] * 2)


NOISE = np.array([0.]*3+[.2]*3+[.05]*3+[.02]+[.01]*6+[1.5]*8+[0.,0.])/STD


def observe(d):
    yaw = np.arctan2(d.xmat[1, 3], d.xmat[1, 0])
    return np.r_[state(d), yaw, float(d.ncon > 0)] / STD


def model(forward):
    m = build(egg=True)
    if forward:
        m.actuator_forcerange[[3,7]] = [-12,12]
    return m


def nominal(i, s, forward=False):
    v = 100*(s[6]+.01) + 12*s[4] + 55*s[0]
    u = i-50
    bend = (.28*np.clip((u+20)/17, 0, 1) if u < 0 else
            -.44 if u < 4 else .28*np.clip((18-u)/7, 0, 1))
    turn = -8 if 31 <= i < 44 else 23 if 44 <= i < 54 else -2 if 69 <= i < 77 else 0
    leg = [0, .8+bend/2+.126*(0 <= u < 4), -1.5-bend]
    if forward:
        target = .5*np.clip((i-5)/20,0,1)*(i < 54)
        v += target*(1/.087-55)
        turn = -4.05 if 42 <= i < 48 else 32 if 48 <= i < 54 else -10 if 69 <= i < 77 else 0
        if u >= 4:
            bend = .31*np.clip((24-u)/7,0,1)
        leg = [0, .8+bend/2+.154*(0 <= u < 4), -1.5-bend]
    return np.array(leg+[v-turn]+leg+[v+turn])


def metrics(trace, forward=False):
    yaw, contact, up, height, rate = np.asarray(trace).T
    yaw = np.degrees(np.unwrap(yaw))
    # Exclude reset drop and unfinished flights. Use adjacent grounded samples.
    ground = np.flatnonzero((contact > 0) & (np.arange(len(yaw))*DT >= .8))
    if len(ground) < 2:
        raise ValueError("missing ground contacts")
    j = np.diff(ground).argmax()
    a, b = ground[j:j+2]
    air = yaw[b]-yaw[a]
    duration = (b-a-1)*DT
    stable = (up.min() > .7 and height.min() > .24 and contact[-100:].mean() > .9
              and np.max(np.abs(rate[-100:])) < .5)
    ok = stable and duration >= .20 and max(abs(air-90), abs(yaw[b]-90),
                                            abs(yaw[-1]-90)) <= 10
    pre = np.abs(yaw[:a+1]).max()
    post = np.abs(yaw[b:]-yaw[b]).max()
    final_mean = yaw[-150:].mean()
    if forward:
        ok = (stable and duration >= .1 and 85 <= air <= 95 and
              85 <= final_mean <= 95 and pre <= 10 and post <= 10)
    return dict(pre=float(pre),post=float(post),final_mean=float(final_mean),air_deg=float(air), touchdown=float(yaw[b]), final=float(yaw[-1]),
                flight_s=float(duration), stable=bool(stable), success=bool(ok))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = mlp(260, 128, 32)
        self.decoder = mlp(292, 128, 8)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, hist, goal):
        z = self.encoder(goal.flatten(-2)).tanh()
        return self.decoder(torch.cat([hist.flatten(-2), z], -1)).tanh()


@torch.no_grad()
def episode(m, friction, kick, actor=None, goals=None, rng=None, forward=False, noise=None):
    m.geom_friction[:,0] = friction
    d = mj.MjData(m)
    reset(m, d)
    xs, actions, done, trace, poses = [observe(d)], [], [], [], []
    gain = GAIN*.35 if forward else GAIN
    observations = []
    for i in range(N):
        if i == 40:
            d.qvel[5] += kick
            mj.mj_forward(m, d)
            xs[-1] = observe(d)
        measured = xs[-1].copy()
        if noise is not None:
            measured += noise.uniform(-1,1,26)*NOISE
        observations.append(measured)
        u = np.zeros(8)
        if actor is not None:
            hist = torch.tensor(np.array((observations[:1]*9+observations)[-10:]), dtype=torch.float)
            if rng is not None and not forward:
                hist += .002*torch.randn_like(hist)
            u = actor(hist, goals[i]).numpy()
            if rng is not None:
                u = np.clip(u+rng.normal(0, .1, 8), -1, 1)
        base = nominal(i, (measured*STD)[:24] if noise is not None else state(d), forward)
        if forward:
            base[[3,7]] = base[[3,7]].clip(-30,30)
        d.ctrl[:] = base + gain*u
        d.ctrl[[3,7]] = d.ctrl[[3,7]].clip(-30, 30)
        actions.append((d.ctrl-base)/gain)
        poses.append(d.qpos.copy())
        for _ in range(10):
            mj.mj_step(m, d)
            if rng is None:
                trace.append((np.arctan2(d.xmat[1,3], d.xmat[1,0]), d.ncon > 0,
                              d.xmat[1,8], d.qpos[2], d.qvel[5]))
        mj.mj_forward(m, d)
        xs.append(observe(d))
        done.append(float(d.xmat[1,8] < .7 or d.qpos[2] < .24))
        if done[-1] and rng is not None:
            break
    return (torch.tensor(np.array(xs), dtype=torch.float),
            torch.tensor(np.array(actions), dtype=torch.float), torch.tensor(done),
            trace, np.array(poses))


def reference(m, forward=False):
    x, _, _, trace, _ = episode(m, 1., 0., forward=forward)
    goals = x[(torch.arange(N+1)[:,None]+torch.arange(1,11)).clamp_max(N)]
    return x, goals, metrics(trace,forward)


def sample(buffer, n, steps):
    # Each row is one episode. Sample only intact windows, including terminal labels.
    xs, us, ds, lengths, ctx = buffer
    row = torch.randint(len(xs), (n,))
    t = (torch.rand(n)*(lengths[row]-steps+1)).long()
    hist = xs[row[:,None], (t[:,None]+torch.arange(-9,1)).clamp_min(0)]
    idx = t[:,None]+torch.arange(steps)
    return hist, t, ctx[row], us[row[:,None],idx], ds[row[:,None],idx], xs[row[:,None],idx+1]


def pack(replay):
    x,u,d,c = zip(*replay)
    pad = nn.utils.rnn.pad_sequence
    return pad(x,True), pad(u,True), pad(d,True), torch.tensor(list(map(len,u))), torch.tensor(c)


def step(world, x, u, context, ref, t):
    # Local coordinates around the nominal trajectory. The phase is known.
    err = x-ref[t]
    out = world(torch.cat([err, ref[t], u, context], -1))
    return ref[t+1]+.85*err+out[:,:26], out[:,26]


def fit(world, opt, data, ref, batch):
    hist, t, ctx, u, d, target = sample(data,batch,K)
    x = hist[:,-1]
    loss = 0
    for j in range(K):
        x, logit = step(world,x,u[:,j],ctx,ref,t+j)
        loss += F.mse_loss(x,target[:,j]) + F.binary_cross_entropy_with_logits(logit,d[:,j])
    update(loss/K,world,opt)
    return loss.item()/K


def gae(rewards, discounts, values):
    ret = values[-1]
    targets = []
    for r, g, v in zip(reversed(rewards), reversed(discounts), reversed(values[1:])):
        ret = r + g*(.05*v+.95*ret)
        targets.append(ret)
    return torch.cat(targets[::-1])


def improve(world, actor, critic, ao, co, data, ref, goals, batch, forward=False):
    hist, t, ctx, *_ = sample(data,batch,H)
    world.requires_grad_(False)
    critic.requires_grad_(False)
    inputs, rewards, discounts = [], [], []
    survival, objective = 1., 0.
    width = torch.as_tensor(NOISE,dtype=hist.dtype)
    for j in range(H+1):
        x = hist[:,-1]
        inputs.append(torch.cat([x,goals[t].flatten(1),ctx],-1))
        if j == H:
            break
        noise = (2*torch.rand_like(hist)-1)*width if forward else .002*torch.randn_like(hist)
        u = actor(hist+noise,goals[t])
        x, logit = step(world,x,u,ctx,ref,t)
        t = t+1
        e = (x-ref[t]).square()
        r = (torch.exp(-32*e[:,24]) + torch.exp(-12*e[:,9]) +
             torch.exp(-8*e[:,6:9].sum(1)) + torch.exp(-4*e[:,:6].mean(1)) +
             torch.exp(-10*e[:,10:16].mean(1)) - .1*u.square().mean(1))
        objective = objective + survival*r
        g = .99*torch.sigmoid(-logit)
        survival = survival*g
        rewards.append(r.detach())
        discounts.append(g.detach())
        hist = torch.cat([hist[:,1:],x[:,None]],1)
    values = critic(torch.stack(inputs)).squeeze(-1)
    loss = -(objective+survival*values[-1]).mean()
    targets = gae(rewards,discounts,values.detach())
    ao.zero_grad()
    loss.backward()
    norm = nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
    nn.utils.clip_grad_value_(actor.parameters(),.1)
    ao.step()
    world.requires_grad_(True)
    critic.requires_grad_(True)
    features = torch.cat(inputs[:-1]).detach()
    for _ in range(5):
        for idx in torch.randperm(len(features)).chunk(4):
            err = F.mse_loss(critic(features[idx]).flatten(),targets[idx])
            update(err,critic,co)
    return dict(actor_grad=norm.item(), imagined=-loss.item(), critic=err.item())


def evaluate(m, actor, goals, cfg, out, name):
    rng = np.random.default_rng(cfg['eval_seed'])
    forward = cfg.get("forward",False)
    rows = []
    for i in range(cfg['eval_count']):
        mu, kick = (1.,0.) if forward else (rng.uniform(.85,1.15),rng.uniform(-.4,.4))
        *_, trace, poses = episode(m,mu,kick,actor,goals,forward=forward,
                                    noise=rng if forward else None)
        rows.append(dict(mu=mu,kick=kick,**metrics(trace,forward)))
        if i == 0:
            np.save(out/f'{name}.npy',poses)
    (out/f'{name}.json').write_text(json.dumps(rows,indent=2))
    return dict(success=sum(r['success'] for r in rows),
                stable=sum(r['stable'] for r in rows),
                air_mae=float(np.mean([abs(r['air_deg']-90) for r in rows])))


def train(cfg, out):
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    forward = cfg.get("forward",False)
    m = model(forward)
    ref, goals, nominal_result = reference(m,forward)
    actor, world, critic = Policy(), mlp(61,128,27), mlp(287,128,1)
    with torch.no_grad():
        world[-1].weight.mul_(.01)
        world[-1].bias.zero_()
        world[-1].bias[-1] = -5.
    ao = torch.optim.Adam(actor.parameters(),5e-5 if forward else 2e-4,betas=(.9,.95))
    wo = torch.optim.Adam(world.parameters(),2e-4)
    co = torch.optim.Adam(critic.parameters(),2e-4)
    replay = deque(maxlen=cfg['envs']*1000//N)
    print('reference',nominal_result,flush=True)
    print('baseline',evaluate(m,None,goals,cfg,out,'baseline'),flush=True)
    for it in range(1,cfg['iterations']+1):
        for _ in range(cfg['envs']):
            mu = rng.uniform(.85,1.15)
            x,u,d,*_ = episode(m,mu,0.,actor,goals,rng,forward,rng if forward else None)
            if len(u) >= H:
                replay.append((x,u,d,[float(mu)]))
        data = pack(replay)
        wm = fit(world,wo,data,ref,cfg['batch']*10)
        stats = improve(world,actor,critic,ao,co,data,ref,goals,cfg['batch'],forward)
        stats.update(iteration=it,world=wm,episodes=len(replay))
        if it % cfg['save_every'] == 0 or it == cfg['iterations']:
            path = out/f'iter{it}.pt'
            torch.save(dict(actor=actor.state_dict(),world=world.state_dict(),
                            critic=critic.state_dict(),ref=ref,cfg=cfg),path)
            test = Policy()
            test.load_state_dict(torch.load(path,weights_only=True)['actor'])
            *_, trace, poses = episode(m,1.,0.,test,goals,forward=forward)
            np.save(out/f'clean{it}.npy',poses)
            stats['clean'] = metrics(trace,forward)
            stats.update(evaluate(m,test,goals,cfg,out,f'iter{it}'))
        with (out/'metrics.jsonl').open('a') as f:
            print(json.dumps(stats,allow_nan=False),file=f)
        print(stats,flush=True)
