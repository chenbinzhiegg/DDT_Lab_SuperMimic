"""EGG 版四项挑战。保留 course.py 的 Mac 旧场景供回归。"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .course import AMBER, BLUE, geometry
from .mj import DT, HOME, JOINTS, LEGS, SCALE, asset, build, reset, state
from .protocol import fingerprint

TASKS = {"high": "跳越横栏", "double": "两级高台阶", "duck": "降身穿杆", "rough": "崎岖路面"}
HEIGHT = dict(high=.15, double=.14, duck=.41, rough=.065)
EGG = "2f97379aa00cb90201a2c5c79b35ef0414d0f17e0811ff37c45ccd3a07aa83ae"


def terrain(task, h):
    if not np.isfinite(h) or not 0 < h <= .8:
        raise ValueError("尺寸须在 (0, 0.8] m")
    if task == "high":
        return geometry("hurdle", h)
    if task == "double":
        return [("first", (2.11, 0, h/2), (.70, .8, h/2), BLUE),
                ("second", (4.31, 0, h), (1.5, .8, h), (.18, .61, .68))]
    if task == "duck":
        return [("bar", (1.41, 0, h+.02), (.04, .55, .02), AMBER)] + [
            (f"post{i}", (1.41, y, h/2), (.025, .025, h/2), AMBER)
            for i, y in enumerate((-.55, .55))]
    if task == "rough":
        # 两条独立轮迹，各 12 段，每段 18 cm。高度系数固定便于重复。
        profile = [[.35,.65,.95,.55,.25,.6,1,.55,.2,.45,.7,.3],
                   [.15,.35,.55,1,.65,.3,.6,.85,.5,.75,.4,.15]]
        return [(f"tile{j}_{i}", (.81+i*.18, y, z*h/2), (.09, .4, z*h/2),
                 BLUE if (j+i)%2 else (.23,.62,.68))
                for j, y in enumerate((.4, -.4)) for i, z in enumerate(profile[j])]
    raise ValueError(task)


def wheels(t, s, y, yaw):
    v = .85 * np.clip(min(t-.5, 5.5-t), 0, 1)
    speed = v/.087 + 100*(s[6]+.01) + 12*s[4] + 55*(s[0]-v)
    turn = -4*yaw - 3*y - .8*s[5]
    return np.clip([speed-turn, speed+turn], -30, 30)


def control(t, s, task, y, yaw):
    bend = offset = 0.
    if task == "duck":
        bend = .65*np.clip(min(t-1.55, 4.1-t)/.65, 0, 1)
    if task in ("high", "double"):
        # 用整数控制步划分起跳和收腿，避免浮点边界多执行一帧。
        tick = round(t / .02)
        if task == "high":
            start, depth, push, end = 126, .37, .17, 22
        else:
            start, depth, push, end = (130 if tick <= 175 else 201), .28, .126, 18
        u = tick - start
        if u < 0:
            bend = depth*np.clip((u+20)/17.5, 0, 1)
        elif u < 4:
            bend, offset = -.44, push
        else:
            bend = depth*np.clip((end-u)/7, 0, 1)
    a = np.array([0, .8+bend/2+offset, -1.5-bend, 0.]*2)
    a[[3,7]] = wheels(t, s, y, yaw)
    return a


def smooth(x):
    x = min(1., max(0., x))
    return x*x*(3-2*x)


def active(t, s, task, y, yaw, params):
    """在原有平衡反馈上增加髋外展、收腿、着地屈膝和左右腿独立修正。"""
    a = control(t,s,task,y,yaw)
    hip, flex, shift, gain = params
    if task == "rough":
        load = smooth((t-1.)/.6)*smooth((5.-t)/.7)
        roll = -s[7]
        delta = np.clip(gain*(roll+.06*s[3]),-.18,.18)
        for side, sign in ((0,1),(4,-1)):
            bend = load*(flex+sign*delta)
            a[side] = load*(sign*hip - shift*roll)
            a[side+1] += .5*bend
            a[side+2] -= bend
    elif task == "duck":
        phase = smooth(min(t-1.5,4.12-t)/.82)
        a[[0,4]] = [hip*phase,-hip*phase]
        a[[1,5]] = .8 + .5*flex*phase + shift*phase*(1-phase)
        a[[2,6]] = -1.5-flex*phase
    else:
        tick = round(t/.02)
        u = tick-(126 if task=="high" else (130 if tick<=175 else 201))
        land = 23 if task=="high" else 17
        spread = smooth((u-3)/6)*smooth((land+9-u)/11)
        absorb = smooth((u-land+2)/5)*smooth((land+19-u)/16)
        a[[0,4]] = [hip*spread,-hip*spread]
        a[[1,5]] += .5*flex*absorb + shift*spread
        a[[2,6]] -= flex*absorb
    return a


# 髋外展幅度、屈膝幅度、大腿/髋修正、横滚反馈增益。
PARAMS = {"high": (.08,.12,0,0), "double": (.14,.30,.04,0),
          "duck": (.16,.70,.09,0), "rough": (.10,.22,0,1.)}


def verdict(task, r, touched, supported):
    failed = []
    if r[:,4].min() < .7 or r[:,2].min() < .24:
        failed.append("fall")
    if abs(r[:,9]).max() > .30:
        failed.append("lane")
    if r[-1,7] < dict(high=1.9, double=3., duck=1.9, rough=3.)[task]:
        failed.append("distance")
    if not supported or abs(r[-100:,5]).max() > .10 or r[-100:,4].min() < .97:
        failed.append("recovery")
    if task in ("high","duck") and touched - {"floor"}:
        failed.append("strike")
    if task == "double" and not {"first","second"} <= touched:
        failed.append("steps")
    if task == "rough" and not all(any(n.startswith(f"tile{j}_") for n in touched) for j in (0,1)):
        failed.append("terrain")
    if task == "duck" and not (r[:,2].min() < .395 and r[-1,2] > .415):
        failed.append("crouch")
    if r[:,13].max() > 20 or r[:,14].max() > 30:
        failed.append("speed_limit")
    if r[:,15].any():
        failed.append("body_contact")
    if task == "double" and r[:,16].sum() < 50:
        failed.append("first_landing")
    return failed


def rough_control(t, s, task, y, yaw, correction):
    # 保留相同的轮速平衡和对称站姿，移除手写的横滚反馈。
    hip, flex, _, _ = PARAMS["rough"]
    a = active(t, s, task, y, yaw, (hip, flex, 0, 0))
    load = smooth((t-1.)/.6)*smooth((5.-t)/.7)
    delta = load * np.clip(correction(s), -.18, .18)
    a[[1,2,5,6]] += delta * np.array([.5, -1., -.5, 1.])
    return a


def simulate(task, h, out=None, baseline=False, *, correction=None, layout=None,
             legs=None, kick=None):
    if fingerprint(asset()) != EGG:
        raise ValueError("新实验需要同级 DDT_Lab_EGG 的 D1H URDF")
    if correction is not None and (baseline or task != "rough"):
        raise ValueError("差动屈膝策略仅用于崎岖地形")
    if legs is not None and (baseline or correction is not None):
        raise ValueError("六关节策略不能叠加示范控制")
    obs = layout if layout is not None else terrain(task, h)
    m = build(obstacles=obs, egg=True)
    d = mj.MjData(m)
    reset(m, d)
    d.qpos[2] = .50
    mj.mj_forward(m, d)
    feet = [m.body(k+"_foot").id for k in ("FL","FR")]
    touched, rows, actions = set(), [], []
    poses, states = [d.qpos.copy()], [state(d)]
    for i in range(325):
        yaw = np.arctan2(d.xmat[1,3], d.xmat[1,0])
        inputs = (i*.02, states[-1], task, d.qpos[1], yaw)
        if kick is not None and i == kick[0]:
            d.qvel[3:6] += kick[1:]
            mj.mj_forward(m, d)
            states[-1] = state(d)
            inputs = (i*.02, states[-1], task, d.qpos[1], yaw)
        if legs is not None:
            target = np.asarray(legs(i, states[-1]))
            if target.shape != (6,) or not np.isfinite(target).all():
                raise ValueError("六关节目标异常")
            d.ctrl[LEGS] = target
            d.ctrl[[3,7]] = wheels(i*.02, states[-1], d.qpos[1], yaw)
        elif correction is None:
            d.ctrl[:] = control(*inputs) if baseline else active(*inputs, PARAMS[task])
        else:
            d.ctrl[:] = rough_control(*inputs, correction)
        actions.append(d.ctrl.copy())
        for _ in range(10):
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
            support, first, body_contact = set(), set(), False
            for pair in d.contact.geom:
                a,b = pair
                if m.geom_bodyid[b] == 0:
                    a,b = b,a
                if m.geom_bodyid[a] == 0:
                    name = m.geom(a).name
                    touched.add(name)
                    body_contact |= m.geom_bodyid[b] not in feet
                    if name == "first" and d.xpos[m.geom_bodyid[b], 2] > h+.08:
                        first.add(m.geom_bodyid[b])
                    if name == ("second" if task == "double" else "floor"):
                        support.add(m.geom_bodyid[b])
            foot = d.xpos[feet]
            rows.append([d.time,d.qpos[0],d.qpos[2],foot[:,2].min()-.087,d.xmat[1,8],
                         d.qvel[0],int(d.ncon>0),foot[:,0].min(),foot[:,0].max(),d.qpos[1],
                         np.arctan2(d.xmat[1,7],d.xmat[1,8]),np.arctan2(d.xmat[1,3],d.xmat[1,0]),
                         int(set(feet)<=support),abs(d.qvel[6:][LEGS]).max(),abs(d.qvel[[9,13]]).max(),
                         int(body_contact),int(set(feet)<=first)])
        poses.append(d.qpos.copy())
        states.append(state(d))
    r = np.array(rows)
    if not np.isfinite(r).all():
        raise ValueError("非有限物理量")
    failed = verdict(task,r,touched,r[-100:,12].mean() >= .8)
    result = dict(task=task,height=h,passed=not failed,failures=failed,touched=sorted(touched),
                  final_x_m=r[-1,1],peak_y_m=abs(r[:,9]).max(),peak_roll_deg=np.degrees(abs(r[:,10]).max()),
                  peak_yaw_deg=np.degrees(abs(r[:,11]).max()),mean_v_m_s=(r[-1,1]-r[0,1])/r[-1,0],
                  peak_leg_rad_s=r[:,13].max(),peak_wheel_rad_s=r[:,14].max(),
                  min_z_m=r[:,2].min(),peak_wheel_bottom_m=r[:,3].max(),
                  urdf=EGG,mujoco_version=mj.__version__,geometry=obs)
    result["controller"] = "fixed" if baseline else "active"
    if legs is not None:
        result["controller"] = legs.__name__
        result["kick"] = kick
        result["feedback_threshold"] = getattr(legs, "threshold", None)
    if correction is not None:
        result["controller"] = correction.__name__
    result["lane_rms_roll_deg"] = float(np.degrees(np.sqrt(np.mean(r[800:2100,10]**2))))
    result["joint_range_deg"] = np.degrees(np.ptp(np.array(poses)[:,7:][:,LEGS],axis=0)).tolist()
    if out:
        out.mkdir(parents=True,exist_ok=False)
        np.save(out/"qpos.npy",poses)
        np.savez_compressed(out/"reference.npz",qpos=poses,state=states,control=actions,
                            action=(np.array(actions)-HOME)/SCALE,joints=JOINTS,dt=DT,control_dt=DT*10,
                            contact=r[:,6].astype(bool))
        np.savetxt(out/"physics.csv",r,delimiter=",",comments="",header=
                   "t,x,z,wheel_bottom,up_z,vx,contact,wheel_x_min,wheel_x_max,y,roll,yaw,supported,leg_speed,wheel_speed,body_contact,first_landing")
        (out/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task",choices=TASKS)
    p.add_argument("--height",type=float)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--baseline", action="store_true", help="固定髋角的对照组")
    a = p.parse_args()
    result = simulate(a.task, HEIGHT[a.task] if a.height is None else a.height,a.out,a.baseline)
    print({k:v for k,v in result.items() if k not in ("geometry","touched")})
