"""J92 landing curriculum. MuJoCo contact measurements at every physics step."""
import numpy as np
import mujoco as mj
import torch

from methods.jump90 import model, nominal, reset, state, DT

START, END = 71, 119
LENGTH = END-START


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)


def score(trace, stage):
    left,right,z,v,yaw,up,knee,speed = np.asarray(trace).T
    yaw = np.degrees(np.unwrap(yaw))
    airborne = (left<5) & (right<5)
    flights = [(i,j) for i,j in spans(airborne) if i>=500 and j<=1100 and j-i>=50]
    if not flights:
        return dict(passed=False,missing=True)
    a,b = max(flights,key=lambda p:p[1]-p[0])
    gaps = []
    for f in (left,right):
        load = np.flatnonzero(f[b:]>=5)
        if not len(load):
            gaps.append(len(f)-b)
        else:
            gaps.append(max((j-i for i,j in spans(f[b+load[0]:]<5)),default=0))
    bounce = max((j-i for i,j in spans(airborne[b:])),default=0)
    peak = (left+right)[b:].max()
    bend = knee[b]-knee[b:b+100].min()
    angle = yaw[b-1]-yaw[a-1]
    heading = yaw[-150:].mean()
    pre = abs(yaw[:a]).max()
    post = abs(yaw[b:]-yaw[b]).max()
    stable = (up.min()>.7 and z.min()>.25 and z[-1]>.4 and
              abs(v[-100:]).max()<.15 and min(left[-100:].min(),right[-100:].min())>=5)
    landing = (stable and max(gaps)<20 and peak<1350 and bend>.12 and b-a>=125)
    turn = (85<=angle<=95 and 85<=heading<=95 and pre<=10 and post<=10)
    passed = landing and (turn if stage=='C' else abs(heading)<10)
    return dict(passed=bool(passed), landing=bool(landing), stable=bool(stable),
                flight_ms=int(2*(b-a)), bounce_ms=int(2*bounce), gap_ms=int(2*max(gaps)),
                peak_N=float(peak), flex_deg=float(np.degrees(bend)),
                air_deg=float(angle), heading=float(heading), pre=float(pre), post=float(post),
                rebound_mps=float(max(v[b:b+120])), leg_speed=float(speed.max()))


def control(i,s,stage):
    a = nominal(i,s,True)
    if stage!='C':
        v = 100*(s[6]+.01)+12*s[4]+55*s[0]
        if stage=='B':
            v += (1/.087-55)*.5*np.clip((i-5)/20,0,1)*(i<54)
        a[[3,7]] = v
    return a.clip(-30,30)


def loads(m,d,feet):
    f = [0.,0.]
    force = np.zeros(6)
    for j,c in enumerate(d.contact):
        mj.mj_contactForce(m,d,j,force)
        for k,g in enumerate(c.geom):
            body = m.geom_bodyid[g]
            if body in feet:
                f[feet.index(body)] += (2*k-1)*(c.frame.reshape(3,3).T@force[:3])[2]
    return f


def obs(d,prev,peak,support,turn,s=None):
    if s is None:
        s = state(d)
    x = np.array([(s[9]-.44)*10,d.qvel[2],s[6]*5,s[4]/5,
                     (s[12]+s[15]+3), (s[18]+s[21])/20,s[0],s[7]*5,s[5]/4,
                     prev,peak/1000,support],dtype=np.float32)
    if turn:
        yaw = np.arctan2(d.xmat[1,3],d.xmat[1,0])
        x = np.append(x,np.float32((yaw-np.pi/2)*5))
    return x


@torch.no_grad()
def simulate(m,stage,policy=None,mu=1.,kick=0.,rng=None,soft=False,blend=False,sensor=None,launch=None):
    m.geom_friction[:,0] = mu
    ids = [1,2,5,6]
    m.actuator_gainprm[ids,0] = 400
    m.actuator_biasprm[ids,1:3] = [-400,-8]
    d = mj.MjData(m)
    reset(m,d)
    feet = [m.body(side+'_foot').id for side in ('FL','FR')]
    xs,us,ds,poses,trace = [],[],[],[],[]
    prev,peak,support = .18,0.,0.
    noise = 0.
    for i in range(150 if rng is None else END):
        if soft and i in (START,END):
            kp,kd = (150,6) if i==START else (400,8)
            m.actuator_gainprm[ids,0] = kp
            m.actuator_biasprm[ids,1:3] = [-kp,-kd]
        if blend and soft and END<=i<=END+20:
            mix = (i-END)/20
            kp,kd = 150+250*mix,6+2*mix
            m.actuator_gainprm[ids,0] = kp
            m.actuator_biasprm[ids,1:3] = [-kp,-kd]
        if i==START:
            d.qvel[2] += kick
            mj.mj_forward(m,d)
        measured = state(d)
        if sensor is not None:
            width = np.array([0.]*3+[.2]*3+[.05]*3+[.02]+[.01]*6+[1.5]*8)
            measured += sensor.uniform(-1,1,24)*width
        a = control(i,measured,stage)
        if START<=i<END:
            xs.append(obs(d,prev,peak,support,stage=='C',measured))
            if policy is not None:
                hist = torch.from_numpy(np.stack((xs[:1]*9+xs)[-10:]))
                if rng is not None:
                    hist += .005*torch.randn_like(hist)
                action = policy(hist, i-START)
                u = action[0].item()
                if rng is not None:
                    noise = .75*noise+rng.normal(0,.1)
                    u = np.clip(u+noise,-1.,1.)
                # Positive flexion shortens the leg. No prescribed landing angles.
                bend = .55*u
                a[[1,5]] = .8+bend/2
                a[[2,6]] = -1.5-bend
                prev = u
                if stage=='C':
                    steering = action[1].item()
                    if rng is not None:
                        steering = np.clip(steering+rng.normal(0,.1),-1.,1.)
                    # Limit differential authority to the remaining wheel headroom.
                    margin = min(6.,30-abs(a[3]),30-abs(a[7]))
                    delta = steering*margin
                    a[3] -= delta
                    a[7] += delta
                    us.append([u,delta/6])
                else:
                    us.append([u])
        if blend and policy is not None and END<=i<END+20:
            # Smooth handoff to the normal standing controller after policy control.
            bend = .55*prev*(1-(i-END)/20)
            a[[1,5]] = .8+bend/2
            a[[2,6]] = -1.5-bend
        if launch is not None and 30<=i<END:
            launch(i,d,measured,a)
        d.ctrl[:] = a
        if rng is None:
            poses.append(d.qpos.copy())
        peak,support = 0.,0.
        if rng is not None and i<START-1:
            mj.mj_step(m,d,nstep=10)
        else:
            for _ in range(10):
                if rng is None:
                    row = [d.qpos[2],d.qvel[2],np.arctan2(d.xmat[1,3],d.xmat[1,0]),
                           d.xmat[1,8],(d.qpos[9]+d.qpos[13])/2,
                           np.abs(d.qvel[[6,7,8,10,11,12]]).max()]
                mj.mj_step(m,d)
                f = loads(m,d,feet)
                peak = max(peak,sum(f))
                support += .1*(min(f)>=5)
                if rng is None:
                    trace.append(f+row)
        mj.mj_forward(m,d)
        if START<=i<END:
            ds.append(float(d.xmat[1,8]<.7 or d.qpos[2]<.25))
            if rng is not None and ds[-1]:
                break
    xs.append(obs(d,prev,peak,support,stage=='C'))
    if rng is None:
        return score(trace,stage),np.array(poses),np.array(trace)
    return (torch.from_numpy(np.stack(xs)),torch.tensor(us,dtype=torch.float),
            torch.tensor(ds),[float(mu)])
