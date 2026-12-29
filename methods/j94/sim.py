"""J94 MuJoCo 运行器：固定 PD 主环境、只读 J93/J92 原变增益环境（用于离线原始采集与 R0-R2 系统参照）。"""
import numpy as np
import mujoco as mj
import torch

import methods.landing as L
from methods.j93 import Driver
from methods.j92 import Actor as J92Actor
from methods.j94.scoring import score_strict, score_j92_compat, t1_liftoff_info, TRACE_COLS
from methods.j94.observation import build_frame_np, HOME_Q, NOISE_HW_NP, SCALE_NP
from methods.j94.state import build_state_np, S_DIM

FEET_SIDES = ('FL', 'FR')
LEG_ACT_IDX = [0, 1, 2, 4, 5, 6]
WHEEL_ACT_IDX = [3, 7]


def set_fixed_gains(m):
    for i in range(8):
        j = i % 4
        kp, kd = [600.0, 400.0, 400.0, 0.0][j], [8.0, 8.0, 8.0, 0.6][j]
        if j == 3:
            m.actuator_gainprm[i, 0] = kd
            m.actuator_biasprm[i, 0] = 0.0
            m.actuator_biasprm[i, 1:3] = [0.0, -kd]
        else:
            m.actuator_gainprm[i, 0] = kp
            m.actuator_biasprm[i, 0] = 0.0
            m.actuator_biasprm[i, 1:3] = [-kp, -kd]
        m.actuator_forcerange[i] = [-12.0, 12.0] if j == 3 else [-80.0, 80.0]


def assert_fixed_gains(m):
    for i in range(8):
        j = i % 4
        expected_g = [600.0, 400.0, 400.0, 0.6][j]
        assert abs(float(m.actuator_gainprm[i, 0]) - expected_g) < 1e-6, f'gain changed at actuator {i}'


def build_fixed_model():
    m = L.model(True)
    set_fixed_gains(m)
    assert_fixed_gains(m)
    return m


def build_variable_model():
    return L.model(True)


def contact_force_split(m, d, feet_ids):
    f = [0.0, 0.0]
    nonwheel = 0.0
    force = np.zeros(6)
    fw = np.zeros(3)
    for j, c in enumerate(d.contact):
        mj.mj_contactForce(m, d, j, force)
        b1 = m.geom_bodyid[c.geom[0]]
        b2 = m.geom_bodyid[c.geom[1]]
        is_wheel_ground = ((b1 in feet_ids) and b2 == 0) or ((b2 in feet_ids) and b1 == 0)
        if not is_wheel_ground:
            nonwheel += float(np.linalg.norm(force[:3]))
        fw[:] = c.frame.reshape(3, 3).T @ force[:3]
        for k, g in enumerate(c.geom):
            body = m.geom_bodyid[g]
            if body in feet_ids:
                f[feet_ids.index(body)] += (2 * k - 1) * fw[2]
    return max(0.0, f[0]), max(0.0, f[1]), nonwheel


def make_trace_row(m, d, yaw0, fl, fr, nonwheel):
    R = d.xmat[1].reshape(3, 3)
    yaw = np.arctan2(R[1, 0], R[0, 0])
    fwd = d.qvel[0] * np.cos(yaw0) + d.qvel[1] * np.sin(yaw0)
    knee = (d.qpos[9] + d.qpos[13]) * 0.5
    leg_spd = float(np.abs(d.qvel[[6, 7, 8, 10, 11, 12]]).max())
    roll_deg = float(np.degrees(np.arctan2(R[2, 1], R[2, 2])))
    pitch_deg = float(np.degrees(np.arctan2(-R[2, 0], np.sqrt(R[2, 1] ** 2 + R[2, 2] ** 2))))
    w_spd = float(max(abs(d.qvel[9]), abs(d.qvel[13])))
    return [fl, fr, float(d.qpos[2]), float(d.qvel[2]), yaw, float(R[2, 2]), knee, leg_spd, fwd,
            nonwheel, roll_deg, pitch_deg, w_spd]


class InputManifest:
    """一次性生成完整输入清单，按 (回合编号, 控制步, 通道) 索引；提前终止不改变后续随机流。"""

    def __init__(self, group, seed, count, condition='sensors', nominal_go_ms=520.0, target_deg=90.0, speed_mps=0.5):
        self.group = group
        self.seed = int(seed)
        self.count = int(count)
        self.condition = condition
        self.nominal_go_ms = nominal_go_ms
        self.target_deg = np.broadcast_to(np.asarray(target_deg, dtype=float), (count,)).astype(float).copy()
        self.speed_mps = np.broadcast_to(np.asarray(speed_mps, dtype=float), (count,)).astype(float).copy()
        self.mu = np.ones(count, dtype=np.float64)
        self.kick_z = np.zeros(count, dtype=np.float64)
        self.noise_u = np.zeros((count, 151, 36), dtype=np.float64)
        self.gyro_bias = np.zeros(count, dtype=np.float64)
        self.delay = np.zeros(count, dtype=np.int64)
        self.go_ms = np.full(count, float(nominal_go_ms), dtype=np.float64)
        self.noise_on = np.ones(count, dtype=bool)
        self.j93_sensor_u = np.zeros((count, 150, 24), dtype=np.float64)

        group_tag = sum(ord(c) * (k + 1) for k, c in enumerate(group))
        for i in range(count):
            ss1, ss2, ss3 = np.random.SeedSequence([self.seed, group_tag, i]).spawn(3)
            rng1, rng2, rng3 = np.random.default_rng(ss1), np.random.default_rng(ss2), np.random.default_rng(ss3)
            if condition in ('physics', 'combined', 'train_phys', 'train_noisy_all'):
                self.mu[i] = rng1.uniform(0.9, 1.1)
            if condition in ('physics', 'combined', 'train_phys'):
                self.kick_z[i] = rng1.uniform(-0.06, 0.06)
            if condition in ('sensors', 'combined', 'noise_std', 'train_noisy_all'):
                self.noise_u[i] = rng2.uniform(-1.0, 1.0, size=(151, 36))
            if condition == 'combined':
                self.gyro_bias[i] = rng3.uniform(-0.05, 0.05)
            self.j93_sensor_u[i] = np.random.default_rng([self.seed, group_tag, i]).uniform(-1.0, 1.0, (150, 24))

        if condition == 'combined':
            delays = np.array([0] * 64 + [1] * 64 + [2] * 64 + [3] * 64, dtype=np.int64)
            np.random.default_rng(np.random.SeedSequence([self.seed, group_tag, 999])).shuffle(delays)
            self.delay[:] = delays[:count]

    def go_external(self, i, step_idx):
        g = self.go_ms[i]
        if np.isnan(g):
            return 0.0
        return 1.0 if step_idx * 20.0 >= g - 1e-9 else 0.0

    def has_noise(self, i=None):
        base = self.condition in ('sensors', 'combined', 'noise_std', 'train_noisy_all')
        return base if i is None else (base and bool(self.noise_on[i]))

    def to_dict(self):
        import hashlib
        return dict(group=self.group, seed=self.seed, count=self.count, condition=self.condition,
                    nominal_go_ms=float(self.nominal_go_ms),
                    mu=self.mu.tolist(), kick_z=self.kick_z.tolist(), gyro_bias=self.gyro_bias.tolist(),
                    delay=self.delay.tolist(), go_ms=self.go_ms.tolist(), target_deg=self.target_deg.tolist(),
                    speed_mps=self.speed_mps.tolist(),
                    noise_sha256=hashlib.sha256(self.noise_u.tobytes()).hexdigest())


def _physics_window(m, d, feet_ids, yaw0, jlow8, jhigh8, jlim8, record_tau=False):
    rows = []
    sub_loads = np.zeros((10, 2), dtype=np.float64)
    sub_taus = np.zeros((10, 8), dtype=np.float64) if record_tau else None
    sub_q = np.zeros((10, 8), dtype=np.float64) if record_tau else None
    sub_dq = np.zeros((10, 8), dtype=np.float64) if record_tau else None
    nw_max = 0.0
    leg_sat = 0
    whl_sat = 0
    oob_max = 0.0
    for s in range(10):
        mj.mj_step(m, d)
        fl, fr, nw = contact_force_split(m, d, feet_ids)
        sub_loads[s, 0] = fl
        sub_loads[s, 1] = fr
        nw_max = max(nw_max, nw)
        rows.append(make_trace_row(m, d, yaw0, fl, fr, nw))
        taus = d.actuator_force
        leg_sat += int(np.sum(np.abs(taus[LEG_ACT_IDX]) >= 79.99))
        whl_sat += int(np.sum(np.abs(taus[WHEEL_ACT_IDX]) >= 11.999))
        qleg = d.qpos[7:15]
        oob = np.maximum(np.maximum(jlow8 - qleg, qleg - jhigh8), 0.0) * jlim8
        oob_max = max(oob_max, float(oob.max()))
        if record_tau:
            sub_taus[s] = taus
            sub_q[s] = qleg
            sub_dq[s] = d.qvel[6:14].copy()
    mj.mj_forward(m, d)
    sl = sub_loads
    info = dict(
        load_mean=sl.mean(axis=0) / 1000.0,
        supp_frac=(sl >= 5.0).mean(axis=0),
        air_frac=float(((sl[:, 0] < 5.0) & (sl[:, 1] < 5.0)).mean()),
        nw_max=nw_max, leg_sat_sub=leg_sat, whl_sat_sub=whl_sat,
        oob_max_rad=float(oob_max), oob_any=bool(oob_max > 1e-6),
    )
    return rows, info, sub_loads, sub_taus, sub_q, sub_dq


def _legacy_j93_obs(d, prev, peak, support, turn, s, yaw_used=None):
    yaw = np.arctan2(d.xmat[1, 3], d.xmat[1, 0]) if yaw_used is None else yaw_used
    x = np.array([(s[9] - .44) * 10, d.qvel[2], s[6] * 5, s[4] / 5,
                  (s[12] + s[15] + 3), (s[18] + s[21]) / 20, s[0], s[7] * 5, s[5] / 4,
                  prev, peak / 1000, support], dtype=np.float32)
    if turn:
        x = np.append(x, np.float32((yaw - np.pi / 2) * 5))
    return x


class _DView:
    def __init__(self, d, yaw_est):
        object.__setattr__(self, '_d', d)
        object.__setattr__(self, '_yaw', yaw_est)

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, '_d'), k)

    @property
    def xmat(self):
        arr = self._d.xmat.copy()
        yt = np.arctan2(arr[1, 3], arr[1, 0])
        delta = object.__getattribute__(self, '_yaw') - yt
        c, s = np.cos(delta), np.sin(delta)
        r0x, r0y, r1x, r1y = arr[0, 0], arr[0, 3], arr[1, 0], arr[1, 3]
        rot = np.array([[c, -s], [s, c]]) @ np.array([[r0x, r0y], [r1x, r1y]])
        arr[0, 0], arr[0, 3] = rot[0]
        arr[1, 0], arr[1, 3] = rot[1]
        return arr


def run_j93_legacy(m_proto, frozen, driver=None, stage='C', mu=1.0, kick=0.0, sensor_u=None,
                   soft=True, blend=True, stop_on_fall=False, use_estimated_yaw=False, truth_used=True):
    """复刻 landing.simulate 的增益调度与控制结构，默认跑满 150 控制步（不提前 break）。"""
    m = m_proto
    ids = [1, 2, 5, 6]
    m.geom_friction[:, 0] = float(mu)
    m.actuator_gainprm[ids, 0] = 400.0
    m.actuator_biasprm[ids, 1:3] = [-400.0, -8.0]
    d = mj.MjData(m)
    L.reset(m, d)
    feet_ids = [m.body(side + '_foot').id for side in FEET_SIDES]
    yaw0 = float(np.arctan2(d.xmat[1, 3], d.xmat[1, 0]))
    leg_low = m.jnt_range[1:9, 0]
    leg_high = m.jnt_range[1:9, 1]
    jlim8 = m.jnt_limited[1:9].astype(float)

    xs = []
    prev, peak, support = .18, 0., 0.
    trace = []
    u_phys_list, gain_kp_list, gain_kd_list = [], [], []
    qpos_b, qvel_b = [d.qpos.copy()], [d.qvel.copy()]
    sub_taus_all, sub_q_all, sub_dq_all = [], [], []
    yaw_est = yaw0
    leg_sat_tot = whl_sat_tot = 0
    oob_max_tot, oob_steps, nw_max_tot = 0.0, 0, 0.0
    nonfinite = False
    steps_run = 0
    poses = []

    for i in range(150):
        if soft and i in (L.START, L.END):
            kp, kd = (150.0, 6.0) if i == L.START else (400.0, 8.0)
            m.actuator_gainprm[ids, 0] = kp
            m.actuator_biasprm[ids, 1:3] = [-kp, -kd]
        if blend and soft and L.END <= i <= L.END + 20:
            mix = (i - L.END) / 20.0
            kp, kd = 150 + 250 * mix, 6 + 2 * mix
            m.actuator_gainprm[ids, 0] = kp
            m.actuator_biasprm[ids, 1:3] = [-kp, -kd]
        if i == L.START and kick != 0.0:
            d.qvel[2] += kick
            mj.mj_forward(m, d)

        measured = L.state(d)
        if sensor_u is not None:
            width = np.array([0.] * 3 + [.2] * 3 + [.05] * 3 + [.02] + [.01] * 6 + [1.5] * 8)
            measured = measured + sensor_u[i] * width

        R = d.xmat[1].reshape(3, 3)
        wz_world = float((R @ d.qvel[3:6])[2])
        yaw_est += 0.02 * wz_world
        yaw_for_ctrl = yaw_est if use_estimated_yaw else None
        d_ctrl = _DView(d, yaw_est) if use_estimated_yaw else d

        a = L.control(i, measured, stage)
        if L.START <= i < L.END:
            xs.append(_legacy_j93_obs(d, prev, peak, support, stage == 'C', measured, yaw_for_ctrl))
            if frozen is not None:
                hist = torch.from_numpy(np.stack((xs[:1] * 9 + xs)[-10:]))
                action = frozen(hist, i - L.START)
                u0 = float(action[0].item())
                bend = .55 * u0
                a[[1, 5]] = .8 + bend / 2
                a[[2, 6]] = -1.5 - bend
                prev = u0
                if stage == 'C' and np.ndim(action) > 0 and len(action) > 1:
                    steering = float(action[1].item())
                    margin = min(6., 30 - abs(a[3]), 30 - abs(a[7]))
                    delta = steering * margin
                    a[3] -= delta
                    a[7] += delta
        if blend and frozen is not None and L.END <= i < L.END + 20:
            bend = .55 * prev * (1 - (i - L.END) / 20)
            a[[1, 5]] = .8 + bend / 2
            a[[2, 6]] = -1.5 - bend
        if driver is not None and 30 <= i < L.END:
            driver(i, d_ctrl, measured, a)
        a[[3, 7]] = np.clip(a[[3, 7]], -30.0, 30.0)
        a[[0, 1, 2, 4, 5, 6]] = np.clip(a[[0, 1, 2, 4, 5, 6]],
                                        m.jnt_range[[1, 2, 3, 5, 6, 7], 0], m.jnt_range[[1, 2, 3, 5, 6, 7], 1])

        u_phys_list.append(a.copy())
        gain_kp_list.append(np.array([m.actuator_gainprm[k, 0] for k in range(8)]))
        gain_kd_list.append(np.array([-m.actuator_biasprm[k, 2] for k in range(8)]))
        d.ctrl[:] = a
        poses.append(d.qpos.copy())
        rows, info, sub_loads, sub_taus, sub_q, sub_dq = _physics_window(
            m, d, feet_ids, yaw0, leg_low, leg_high, jlim8, record_tau=True)
        trace.extend(rows)
        leg_sat_tot += info['leg_sat_sub']
        whl_sat_tot += info['whl_sat_sub']
        oob_max_tot = max(oob_max_tot, info['oob_max_rad'])
        oob_steps += int(info['oob_any'])
        nw_max_tot = max(nw_max_tot, info['nw_max'])
        peak = float((sub_loads[:, 0] + sub_loads[:, 1]).max())
        support = float(((sub_loads[:, 0] >= 5) & (sub_loads[:, 1] >= 5)).mean())
        sub_taus_all.append(sub_taus)
        sub_q_all.append(sub_q)
        sub_dq_all.append(sub_dq)
        qpos_b.append(d.qpos.copy())
        qvel_b.append(d.qvel.copy())
        steps_run = i + 1
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            nonfinite = True
            break
        if stop_on_fall and (d.xmat[1, 8] < .7 or d.qpos[2] < .25):
            break

    tr = np.asarray(trace, dtype=np.float64)
    if len(tr) < 1500:
        pad_row = tr[-1].copy() if len(tr) else np.zeros(TRACE_COLS)
        tr_pad = np.vstack([tr, np.repeat(pad_row[None], 1500 - len(tr), axis=0)])
    else:
        tr_pad = tr[:1500]
    legacy_sc = L.score(tr_pad[:, :8], stage) if not nonfinite and len(tr) > 0 else dict(passed=False, missing=True)
    strict_sc = score_strict(tr_pad, dt=0.002, early_reset=(steps_run < 150 or nonfinite),
                             target_deg=90.0 if stage == 'C' else 0.0,
                             straight=(stage != 'C'), yaw0=yaw0)
    t1 = t1_liftoff_info(tr_pad)
    extra = dict(
        nonfinite=nonfinite, early_reset=(steps_run < 150), steps_run=steps_run,
        leg_sat_rate=float(leg_sat_tot / max(1, steps_run * 10 * 6)),
        wheel_sat_rate=float(whl_sat_tot / max(1, steps_run * 10 * 2)),
        joint_oob_max_rad=float(oob_max_tot), joint_oob_step_count=int(oob_steps),
        nonwheel_max_N=float(nw_max_tot), poses=np.asarray(poses),
        u_phys=np.asarray(u_phys_list), kp_per_step=np.asarray(gain_kp_list), kd_per_step=np.asarray(gain_kd_list),
        qpos_b=np.asarray(qpos_b), qvel_b=np.asarray(qvel_b),
        sub_taus=np.asarray(sub_taus_all), sub_q=np.asarray(sub_q_all), sub_dq=np.asarray(sub_dq_all),
        t1_liftoff=t1, self_collision_status='untested',
        truth_used=truth_used and not use_estimated_yaw, manual_timing=True,
        yaw_source=('gyro_integrated_estimator' if use_estimated_yaw else 'simulator_ground_truth'),
    )
    return dict(strict=strict_sc, j92=legacy_sc, trace=tr_pad, extra=extra)




def _first_liftoff_ctrl(loads_sub):
    """First valid main liftoff control step: bilateral unloading sustained >=100 ms (50 substeps)
    AFTER bilateral support has been established, so reset drop/settling is never a liftoff."""
    loads_sub = np.asarray(loads_sub)
    if loads_sub.ndim != 3 or loads_sub.shape[0] == 0:
        return None
    L = loads_sub.shape[0]
    both_sup = ((loads_sub[:, :, 0] >= 5.0) & (loads_sub[:, :, 1] >= 5.0)).reshape(-1)
    sup_idx = np.flatnonzero(both_sup)
    if len(sup_idx) == 0:
        return None
    air = ((loads_sub[:, :, 0] < 5.0) & (loads_sub[:, :, 1] < 5.0)).reshape(-1)
    n = L * 10
    i = int(sup_idx[0]) + 1
    while i < n:
        if air[i]:
            j = i
            while j < n and air[j]:
                j += 1
            if j - i >= 50:
                return int(i // 10)
            i = j
        else:
            i += 1
    return None


def _first_touch_ctrl(loads_sub):
    """First touchdown control step after valid liftoff: first substep at or after liftoff where the
    continuous bilateral-air segment ends (at least one wheel >=5N), or after falling to touch."""
    loads_sub = np.asarray(loads_sub)
    ls = _first_liftoff_ctrl(loads_sub)
    if ls is None:
        return None
    L = loads_sub.shape[0]
    air = ((loads_sub[:, :, 0] < 5.0) & (loads_sub[:, :, 1] < 5.0)).reshape(-1)
    n = L * 10
    # scan the exact >=100ms air segment containing liftoff from its start substep
    i = ls * 10
    while i < n and not air[i]:
        i += 1
    while i < n and air[i]:
        i += 1
    if i >= n:
        return None
    return int(min(L - 1, i // 10))


def inverse_pd_norm_target(model_proto, sub_q, sub_dq, sub_tau, kp_per_step, kd_per_step=None, kd_wheel=0.6, amap_center=None, amap_half=None):
    """按固定执行器逆 PD 从记录的实际力矩/位置/速度反解等效目标并限幅。

    规范 8 维顺序为交错执行器顺序 [FL hip,thigh,calf,wheel, FR hip,thigh,calf,wheel]。
    腿力矩饱和或位置越限标记 sat_mask，模仿权重 0.25，其余 1.0。
    """
    T = sub_q.shape[0]
    leg_kp = kp_per_step[:, LEG_ACT_IDX]
    leg_kd = np.full_like(leg_kp, 8.0) if kd_per_step is None else kd_per_step[:, LEG_ACT_IDX]
    q_mid = sub_q.mean(axis=1)[:, LEG_ACT_IDX]
    dq_mid = sub_dq.mean(axis=1)[:, LEG_ACT_IDX]
    tau_mid = sub_tau.mean(axis=1)[:, LEG_ACT_IDX]
    eq_leg = q_mid + (tau_mid + leg_kd * dq_mid) / np.maximum(leg_kp, 1.0)
    dq_wheel = sub_dq.mean(axis=1)[:, WHEEL_ACT_IDX]
    tau_wheel = sub_tau.mean(axis=1)[:, WHEEL_ACT_IDX]
    v_eq_wheel = dq_wheel + tau_wheel / kd_wheel

    canon = np.zeros((T, 8), dtype=np.float64)
    canon[:, [0, 1, 2]] = eq_leg[:, 0:3]
    canon[:, 3] = v_eq_wheel[:, 0]
    canon[:, [4, 5, 6]] = eq_leg[:, 3:6]
    canon[:, 7] = v_eq_wheel[:, 1]

    jlow = model_proto.jnt_range[1:9, 0]
    jhigh = model_proto.jnt_range[1:9, 1]
    lo_c = np.array([jlow[0], jlow[1], jlow[2], -30.0, jlow[4], jlow[5], jlow[6], -30.0])
    hi_c = np.array([jhigh[0], jhigh[1], jhigh[2], 30.0, jhigh[4], jhigh[5], jhigh[6], 30.0])
    canon_clipped = np.clip(canon, lo_c, hi_c)
    pos_sat = (np.abs(canon - canon_clipped) > 1e-6)

    taus_mean = sub_tau.mean(axis=1)
    tau_sat = np.zeros((T, 8), dtype=bool)
    tau_sat[:, [0, 1, 2, 4, 5, 6]] = np.abs(taus_mean[:, LEG_ACT_IDX]) >= 79.99
    tau_sat[:, [3, 7]] = np.abs(taus_mean[:, WHEEL_ACT_IDX]) >= 11.999
    sat_mask = pos_sat | tau_sat

    u_norm = np.clip((canon_clipped - amap_center) / amap_half, -1.0, 1.0).astype(np.float32)
    weight = np.where(sat_mask, 0.25, 1.0).astype(np.float32)
    return u_norm, sat_mask, weight


def contact_boundary_features(d, sub_loads_intervals_N, init_load_N):
    """Return per-boundary state contact fields for boundaries 0..T from interval loads list (each (10,2) N)."""
    T = len(sub_loads_intervals_N)
    lm = np.zeros((T + 1, 2), dtype=np.float32)
    sp = np.zeros((T + 1, 2), dtype=np.float32)
    af = np.zeros(T + 1, dtype=np.float32)
    ev_air = np.zeros(T + 1, dtype=np.float32)
    landed = np.zeros(T + 1, dtype=np.float32)
    fl0, fr0 = init_load_N
    lm[0] = [fl0 / 1000.0, fr0 / 1000.0]
    ever = 0.0
    land = 0.0
    sup_once = False
    for k in range(T):
        L = sub_loads_intervals_N[k]
        sup = L >= 5.0
        air = (L[:, 0] < 5.0) & (L[:, 1] < 5.0)
        afrac = float(air.mean())
        if sup.all(axis=1).any():
            sup_once = True
        if sup_once and afrac >= 0.5:
            ever = 1.0
        if ever > 0.5 and sup.any():
            land = 1.0
        lm[k + 1] = L.mean(axis=0) / 1000.0
        sp[k + 1] = sup.mean(axis=0)
        af[k + 1] = afrac
        ev_air[k + 1] = ever
        landed[k + 1] = land
    return lm, sp, af, ev_air, landed


@torch.no_grad()
def run_j94_episode(m_proto, inf, action_center, action_half, manifest, i, target_deg=None, speed_mps=None,
                    fixed_intent=False, record_demo=False, terminate_on_fall=False, compute_reward=False,
                    go_ext_override=None, perturb_hook=None, exploration_std=0.0, generator=None,
                    curriculum_target_deg=None, cpu_threads=1, ref_b_seq=None, interface_tag='task', interface_mode='task',
                    start_override=None):
    """在固定 PD 上运行一个 J94 主策略回合。返回 trace、双评分、训练转移（可选）和诊断量。"""
    from methods.j94.policy import init_cstate, step_cstate
    from methods.j94.reward import init_reward_stage, step_reward

    torch.set_num_threads(cpu_threads)
    m = m_proto
    set_fixed_gains(m)
    assert_fixed_gains(m)
    m.geom_friction[:, 0] = float(manifest.mu[i])
    d = mj.MjData(m)
    L.reset(m, d)
    mj.mj_forward(m, d)
    feet_ids = [m.body(side + '_foot').id for side in FEET_SIDES]
    yaw0 = float(np.arctan2(d.xmat[1, 3], d.xmat[1, 0]))
    fl_init, fr_init, _ = contact_force_split(m, d, feet_ids)
    leg_low = m.jnt_range[1:9, 0]
    leg_high = m.jnt_range[1:9, 1]
    jlim8 = m.jnt_limited[1:9].astype(float)
    center_t = torch.tensor(np.asarray(action_center, dtype=np.float32), dtype=torch.float32)
    half_t = torch.tensor(np.asarray(action_half, dtype=np.float32), dtype=torch.float32)

    tdeg = float(manifest.target_deg[i]) if target_deg is None else float(target_deg)
    spd = float(manifest.speed_mps[i]) if speed_mps is None else float(speed_mps)
    reward_target_rad = float(np.deg2rad(curriculum_target_deg if curriculum_target_deg is not None else tdeg))
    noise_active = manifest.has_noise(i)
    gyro_bias = float(manifest.gyro_bias[i])
    delay_steps = int(manifest.delay[i])

    obs0 = build_frame_np(d, np.zeros(8), speed_cmd=spd,
                          noise_u=manifest.noise_u[i, 0] if noise_active else None,
                          gyro_bias_z=gyro_bias, step_idx=0)
    cs = init_cstate(inf, torch.from_numpy(obs0)[None], torch.tensor([np.deg2rad(tdeg)]),
                     torch.tensor([spd]), fixed_intent=fixed_intent)
    s_init_override = None
    rstage_override = None
    if start_override is not None:
        d.qpos[:] = start_override['qpos']
        d.qvel[:] = start_override['qvel']
        mj.mj_forward(m, d)
        if start_override.get('cs') is not None:
            cs = start_override['cs']
        else:
            obs_init = build_frame_np(d, np.zeros(8), speed_cmd=spd,
                                      noise_u=manifest.noise_u[i, 0] if noise_active else None,
                                      gyro_bias_z=gyro_bias, step_idx=int(start_override.get('t0', 0)))
            cs = init_cstate(inf, torch.from_numpy(obs_init)[None], torch.tensor([np.deg2rad(tdeg)]),
                             torch.tensor([spd]), fixed_intent=fixed_intent)
            cs['hist'] = cs['hist'].clone()
            cs['hist'][:] = cs['hist'][0, -1][None]
        obs0 = build_frame_np(d, cs['hist'][0, -1, 25:33].numpy(), speed_cmd=spd,
                              noise_u=manifest.noise_u[i, 0] if noise_active else None,
                              gyro_bias_z=gyro_bias, step_idx=int(start_override.get('t0', 0)))
        cs['hist'] = torch.cat([cs['hist'][:, 1:, :], torch.from_numpy(obs0)[None, None, :]], dim=1)
        if 's_init' in start_override:
            s_init_override = start_override['s_init']
        if 'rstage' in start_override:
            rstage_override = start_override['rstage']

    # initial state s_0 before step 0 (contact features from mj_forward at reset)
    sup0 = np.array([fl_init >= 5.0, fr_init >= 5.0], dtype=np.float32).mean()
    s_init = np.zeros(S_DIM, dtype=np.float32)
    from methods.j94.state import build_initial_state_np, build_state_np
    s_init = build_initial_state_np(d, np.array([fl_init, fr_init]), [fl_init >= 5.0, fr_init >= 5.0], 0.0)
    # s_init[S_LOAD] already divided by 1000 in build_initial_state_np; pass load_info=(lm/1000) to build_state_np

    trace, poses = [], []
    qpos_b_train, qvel_b_train = [d.qpos.copy()], [d.qvel.copy()]
    sub_taus_list, sub_q_list, sub_dq_list = [], [], []
    obs_cur_list = [None] * 151
    states_boundary = [s_init]
    u_wm_list, u_exec_list, u_policy_list, ctrl_sent_list, ctrl_target_list = [], [], [], [], []
    reward_list, done_list, trunc_list, intent_list, go_enter_list, no_go_flag_list = [], [], [], [], [], []
    reward_parts_tot = {}
    loads_intervals = []
    w_diff_target, w_diff_sent, calf_target, calf_sent = [], [], [], []
    yaw_est_list, tau_target_phys = [], []
    leg_sat_tot = whl_sat_tot = 0
    oob_max_tot, oob_steps, nw_max_tot = 0.0, 0, 0.0
    nonfinite = False
    early_reset = False
    term_reason = None
    steps_run = 0
    ever_air_flag = 0.0
    landed_flag = 0.0
    sup_once_flag = False
    rstage = (rstage_override if rstage_override is not None else init_reward_stage(1, 'cpu')) if compute_reward else None
    if s_init_override is not None:
        states_boundary[0] = np.asarray(s_init_override, dtype=np.float32)
    no_go_ep = bool(manifest.go_ms[i] != manifest.go_ms[i]) if go_ext_override is None else False
    target_rad_t = torch.tensor([reward_target_rad], dtype=torch.float32)
    speed_t = torch.tensor([spd], dtype=torch.float32)
    ctx_val = (float(manifest.mu[i]) - 1.0) * 10.0

    for k in range(150):
        assert_fixed_gains(m)
        if abs(manifest.kick_z[i]) > 0 and k == 71:
            d.qvel[2] += float(manifest.kick_z[i])
            mj.mj_forward(m, d)
            # update boundary state s at interval k start? Kick is external perturbation after boundary s_k recorded;
            # keep logged s_k as pre-kick state and next transition sees kick effect (WM context covers mu only; note kick physics)

        last_u = u_exec_list[-1] if u_exec_list else (cs['hist'][0, -1, 25:33].numpy() if start_override is not None else np.zeros(8))
        obs_cur = build_frame_np(d, last_u, speed_cmd=spd,
                                 noise_u=manifest.noise_u[i, k] if noise_active else None,
                                 gyro_bias_z=gyro_bias, step_idx=k)
        obs_cur_list[k] = obs_cur
        go_in = float(cs['go'][0].item())
        go_enter_list.append(go_in)

        go_ext_val = (1.0 if (start_override is not None and go_in > 0.5)
                      else (manifest.go_external(i, k) if go_ext_override is None else float(go_ext_override(k))))
        rf_t = None
        if interface_mode == 'ref' and ref_b_seq is not None:
            rb_len = len(ref_b_seq)
            idx_rf = np.minimum(k + 1 + np.arange(10), rb_len - 1)
            rf_t = torch.from_numpy(np.asarray(ref_b_seq, dtype=np.float32)[idx_rf])[None]
        u_raw, u_exec, ctrl_sent, u_sent, cs, intent_v = step_cstate(
            inf, cs, torch.from_numpy(obs_cur)[None], torch.tensor([go_ext_val]),
            center_t, half_t, delay_steps=delay_steps, exploration_std=exploration_std, generator=generator,
            interface=interface_mode, ref_future=rf_t)
        u_exec_arr = u_exec[0].numpy().copy()
        ctrl_target_arr = (u_exec * half_t + center_t).detach()[0].numpy()
        u_policy_arr = u_raw[0].numpy().copy()
        ctrl_sent_arr = ctrl_sent[0].numpy().copy()
        u_wm_arr = u_sent[0].numpy().copy()

        if perturb_hook is not None and hasattr(perturb_hook, 'before_step'):
            _ret = perturb_hook.before_step(m, d, k, ctrl_sent_arr)
            if _ret is not None:
                ctrl_sent_arr = np.asarray(_ret, dtype=np.float64).copy()
                u_wm_arr = ((ctrl_sent_arr - np.asarray(action_center)) / np.asarray(action_half)).astype(np.float32)
        if not np.isfinite(ctrl_sent_arr).all():
            raise FloatingPointError(f'nonfinite MuJoCo control at step {k}')
        d.ctrl[:] = ctrl_sent_arr
        poses.append(d.qpos.copy())
        rows, info, sub_loads, sub_taus, sub_q, sub_dq = _physics_window(
            m, d, feet_ids, yaw0, leg_low, leg_high, jlim8, record_tau=record_demo)
        trace.extend(rows)
        leg_sat_tot += info['leg_sat_sub']
        whl_sat_tot += info['whl_sat_sub']
        oob_max_tot = max(oob_max_tot, info['oob_max_rad'])
        oob_steps += int(info['oob_any'])
        nw_max_tot = max(nw_max_tot, info['nw_max'])
        steps_run = k + 1
        qpos_b_train.append(d.qpos.copy())
        qvel_b_train.append(d.qvel.copy())

        u_policy_list.append(u_policy_arr); u_exec_list.append(u_exec_arr)
        u_wm_list.append(u_wm_arr); ctrl_sent_list.append(ctrl_sent_arr)
        ctrl_target_list.append(ctrl_target_arr); intent_list.append(intent_v[0].numpy().copy())
        yaw_est_list.append(float(cs['yaw_est'][0].item()))
        w_diff_target.append(0.5 * (ctrl_target_arr[7] - ctrl_target_arr[3]))
        w_diff_sent.append(0.5 * (ctrl_sent_arr[7] - ctrl_sent_arr[3]))
        calf_target.append(0.5 * (ctrl_target_arr[2] + ctrl_target_arr[6]))
        calf_sent.append(0.5 * (ctrl_sent_arr[2] + ctrl_sent_arr[6]))
        loads_intervals.append(sub_loads)
        if record_demo:
            sub_taus_list.append(sub_taus); sub_q_list.append(sub_q); sub_dq_list.append(sub_dq)

        # build s_{k+1} boundary state
        uq4 = []
        for off in range(4):
            idx = k - off
            uq4.append(u_wm_list[idx] if idx >= 0 else np.zeros(8))
        # event flags from interval k loads
        sup_k = sub_loads >= 5.0
        air_k = (sub_loads[:, 0] < 5.0) & (sub_loads[:, 1] < 5.0)
        af_k = float(air_k.mean())
        if sup_k.all(axis=1).any():
            sup_once_flag = True
        if sup_once_flag and af_k >= 0.5:
            ever_air_flag = 1.0
        if ever_air_flag > 0.5 and sup_k.any():
            landed_flag = 1.0
        yaw_now = float(np.arctan2(d.xmat[1, 3], d.xmat[1, 0]) - yaw0)
        s_next = build_state_np(d, uq4, (info['load_mean'], info['supp_frac'], af_k),
                                ever_air_flag, landed_flag, yaw_now)
        states_boundary.append(s_next)

        if compute_reward:
            s_prev_t = torch.from_numpy(states_boundary[k])[None]
            s_next_t = torch.from_numpy(s_next)[None]
            loads_t = torch.from_numpy((sub_loads / 1000.0)[None]).float()
            r_total, rstage, parts, unreq_end = step_reward(
                s_prev_t, s_next_t, torch.from_numpy(u_exec_arr)[None], loads_t,
                None, None, target_rad_t, speed_t,
                torch.tensor([float(cs['go'][0].item())], dtype=torch.float32),
                rstage, hard=True, no_go_mode=torch.tensor([1.0 if no_go_ep else 0.0]),
                timeout_now=torch.tensor([1.0 if k == 149 else 0.0]), interface='task')
            for pk, pv in parts.items():
                reward_parts_tot[pk] = reward_parts_tot.get(pk, 0.0) + float(pv)
            reward_list.append(float(r_total[0].item()))
            fall_flag = (float(d.qpos[2]) < 0.25 or float(d.xmat[1, 8]) < 0.7)
            unreq_flag = bool(unreq_end[0].item() > 0.5)
            # Physical termination (done) is for real fall/nonfinite only; unrequested unload penalty stays
            # a reward penalty (-10) so trajectories continue and record landing consequences (design §3.3).
            done_k = bool(fall_flag or nonfinite)
            done_list.append(1.0 if done_k else 0.0)
            trunc_list.append(0.0)
            if done_k and terminate_on_fall:
                early_reset = True
                term_reason = 'nonfinite' if nonfinite else 'fall'
                break
        elif terminate_on_fall:
            fall_flag = (float(d.qpos[2]) < 0.25 or float(d.xmat[1, 8]) < 0.7)
            if fall_flag:
                early_reset = True
                term_reason = 'fall'
                break

        if perturb_hook is not None and hasattr(perturb_hook, 'after_step'):
            perturb_hook.after_step(m, d, k)
        if nonfinite or (not np.isfinite(d.qpos).all()):
            nonfinite = True
            term_reason = 'nonfinite'
            break

    L_run = steps_run
    if nonfinite and len(trace) < 1500:
        pad_row = np.full(TRACE_COLS, np.nan)
        tr_sc = np.vstack([np.asarray(trace, dtype=np.float64), np.repeat(pad_row[None], 1500 - len(trace), axis=0)])
    else:
        tr_sc = np.asarray(trace, dtype=np.float64)
    strict = score_strict(tr_sc, dt=0.002, early_reset=(early_reset or nonfinite or L_run < 150 and not nonfinite),
                          target_deg=tdeg, straight=(abs(tdeg) < 1e-6), yaw0=yaw0)
    j92 = score_j92_compat(tr_sc) if np.isfinite(tr_sc).all() and len(tr_sc) else dict(passed=False, missing=True)
    t1 = t1_liftoff_info(tr_sc)
    # non-finite safe trace for summary metrics
    extra = dict(
        nonfinite=nonfinite, early_reset=early_reset, term_reason=term_reason, steps_run=L_run,
        yaw_est_final=float(cs['yaw_est'][0].item()),
        yaw_est_mae_deg=0.0,
        leg_sat_rate=float(leg_sat_tot / max(1, L_run * 10 * 6)),
        wheel_sat_rate=float(whl_sat_tot / max(1, L_run * 10 * 2)),
        joint_oob_max_rad=float(oob_max_tot), joint_oob_step_count=int(oob_steps),
        nonwheel_max_N=float(nw_max_tot), poses=np.asarray(poses), t1_liftoff=t1,
        self_collision_status='untested', truth_used=False, manual_timing=False,
        fixed_intent=bool(fixed_intent), delay_steps=delay_steps, mu=float(manifest.mu[i]),
        kick_z=float(manifest.kick_z[i]), gyro_bias_z=float(gyro_bias),
        u_policy=np.asarray(u_policy_list), u_exec=np.asarray(u_exec_list), u_wm=np.asarray(u_wm_list),
        ctrl_target=np.asarray(ctrl_target_list), ctrl_sent=np.asarray(ctrl_sent_list),
        w_diff_target=w_diff_target, w_diff_sent=w_diff_sent,
        calf_target=calf_target, calf_sent=calf_sent, yaw_est_list=yaw_est_list, go_enter_list=go_enter_list,
    )
    # yaw estimate MAE cleanly
    if len(trace) >= 10 and len(yaw_est_list) > 0:
        tr_arr = np.asarray(trace, dtype=np.float64)
        yaw_true_rel_deg = np.degrees(np.unwrap(tr_arr[:, 4] - yaw0))
        errs = []
        for k_idx in range(min(len(yaw_est_list), L_run)):
            errs.append(abs(yaw_est_list[k_idx] - np.degrees(yaw_true_rel_deg[min(len(yaw_true_rel_deg) - 1, (k_idx + 1) * 10 - 1)])))
        extra['yaw_est_mae_deg'] = float(np.mean(errs))
        extra['yaw_est_final_err_deg'] = float(errs[-1])
    else:
        extra['yaw_est_mae_deg'] = 0.0
        extra['yaw_est_final_err_deg'] = 0.0

    out = dict(strict=strict, j92=j92, trace=tr_sc, extra=extra)
    if compute_reward:
        obs_after = build_frame_np(d, u_exec_list[-1], speed_cmd=spd,
                                   noise_u=manifest.noise_u[i, min(150, L_run)] if noise_active else None,
                                   gyro_bias_z=gyro_bias, step_idx=L_run)
        obs_arr = np.asarray(obs_cur_list[:L_run] + [obs_after], dtype=np.float32)
        # go_in array is latch entering step; store entering latch for prefix rebuild and go_during for intent context
        go_latch_arr = np.asarray(go_enter_list, dtype=np.float32)
        ep = dict(
            s=np.asarray(states_boundary[:L_run + 1], dtype=np.float32),
            u_wm=np.asarray(u_wm_list, dtype=np.float32),
            u_exec=np.asarray(u_exec_list, dtype=np.float32),
            reward_parts_sum=reward_parts_tot,
            u_policy=np.asarray(u_policy_list, dtype=np.float32),
            ctrl_sent=np.asarray(ctrl_sent_list, dtype=np.float32),
            ctrl_target=np.asarray(ctrl_target_list, dtype=np.float32),
            reward=np.asarray(reward_list, dtype=np.float32),
            done=np.asarray(done_list, dtype=np.float32),
            trunc=np.asarray(trunc_list, dtype=np.float32),
            mu=float(manifest.mu[i]), ctx=np.asarray([[ctx_val]] * L_run, dtype=np.float32),
            intent=np.asarray(intent_list, dtype=np.float32),
            target_rad=reward_target_rad, speed_mps=spd,
            fixed_intent=bool(fixed_intent), loads_sub=np.asarray(loads_intervals, dtype=np.float32),
            obs_cur=obs_arr.astype(np.float32), go_latch=go_latch_arr,
            go_step=(0 if (start_override is not None and go_enter_list and go_enter_list[0] > 0.5)
                     else (None if (np.isnan(manifest.go_ms[i]) or go_ext_override is not None) else int(round(manifest.go_ms[i] / 20.0)))),
            no_go_mode=1.0 if no_go_ep else 0.0, interface=interface_tag, ref_id=-1,
            go_ms_nominal=float(manifest.go_ms[i]),
            liftoff_step=_first_liftoff_ctrl(np.asarray(loads_intervals)),
            touch_step=_first_touch_ctrl(np.asarray(loads_intervals)),
        )
        if L_run > 0 and done_list[-1] == 0.0 and L_run == 150:
            ep['trunc'][-1] = 1.0
        if ref_b_seq is not None:
            rb_arr = np.asarray(ref_b_seq, dtype=np.float32)
            idx_r = np.minimum(np.arange(L_run + 1), len(rb_arr) - 1)
            ep['ref_b'] = rb_arr[idx_r]
        ep['interface'] = interface_tag
        ep['qpos_b'] = np.asarray(qpos_b_train[:L_run + 1], dtype=np.float64)
        ep['qvel_b'] = np.asarray(qvel_b_train[:L_run + 1], dtype=np.float64)
        out['episode'] = ep
    if record_demo:
        out['demo'] = dict(sub_taus=np.asarray(sub_taus_list), sub_q=np.asarray(sub_q_list),
                           sub_dq=np.asarray(sub_dq_list), u_phys=np.asarray(ctrl_target_list),
                           kp_per_step=np.full((L_run, 8), 0.0))
    return out


# ---------------------------------------------------------------------------
# Fixed-PD offline demonstration teacher (never used by J94 policy/training/eval).
# ---------------------------------------------------------------------------

class FixedPDTeacher:
    def __init__(self, source, params=None):
        self.source = source
        # params: bend_scale, flex_bias, yaw_hold_kp, yaw_target_deg, straight_bend_scale, straight_flex_bias
        self.params = params or (1.2, 0.15, 3.0, 90.0, 1.0, 0.15)
        self._default_params = (params is None)
        self._la = None
        self._frozen = None
        self._pol_st = None

    def _setup(self):
        if self._frozen is not None:
            return
        from methods.j93 import landing as j93_landing, Launch
        self._frozen = j93_landing('experiments/J92C-44/95.pt')
        saved = torch.load('experiments/J93-43/120.pt', map_location='cpu', weights_only=True)
        self._la = Launch(saved['actor']['ref'])
        self._la.load_state_dict(saved['actor'])
        self._la.eval()

    @torch.no_grad()
    def rollout(self, model_proto, mu=1.0, noise_u24=None, record_tau=True):
        self._setup()
        m = model_proto
        set_fixed_gains(m)
        assert_fixed_gains(m)
        m.geom_friction[:, 0] = float(mu)
        d = mj.MjData(m)
        L.reset(m, d)
        mj.mj_forward(m, d)
        feet_ids = [m.body(side + '_foot').id for side in FEET_SIDES]
        yaw0 = float(np.arctan2(d.xmat[1, 3], d.xmat[1, 0]))
        leg_low = m.jnt_range[1:9, 0]
        leg_high = m.jnt_range[1:9, 1]
        jlim8 = m.jnt_limited[1:9].astype(float)
        bs, fb, yk, yt, sbs, sfb = self.params
        src = self.source
        if src == 'A3' and self._default_params:
            sbs, sfb = 1.0, 0.05

        drv = None
        frozen = self._frozen
        if src == 'D43':
            drv = Driver(self._la, reference=self._la.ref.numpy(), brake=True, boost=True)
        elif src == 'Dfixed':
            drv = Driver(None, reference=None, brake=True, boost=True)
        elif src == 'C43':
            drv = Driver(self._la, reference=None, brake=True, boost=False)
        pol_st = None
        if src in ('A3', 'B'):
            path = 'experiments/J92A3-43/5.pt' if src == 'A3' else 'experiments/J92B-43/5.pt'
            s2 = torch.load(path, map_location='cpu', weights_only=True)
            pol_st = J92Actor(False, False)
            pol_st.load_state_dict(s2['actor'])
            pol_st.eval()

        trace, poses = [], []
        xs, prev, peak, support = [], .18, 0., 0.
        touched = False
        qpos_b, qvel_b = [d.qpos.copy()], [d.qvel.copy()]
        u_cmd_list, sub_taus_all, sub_q_all, sub_dq_all, loads_list = [], [], [], [], []
        leg_sat_tot = whl_sat_tot = 0
        nonfinite = False
        L_run = 150
        for i in range(150):
            s = L.state(d)
            measured = s if noise_u24 is None else s + noise_u24[i] * np.array([0.] * 3 + [.2] * 3 + [.05] * 3 + [.02] + [.01] * 6 + [1.5] * 8)
            if src == 'walk':
                v = 55 * (s[0] - 0.5) + 100 * (s[6] + 0.01) + 12 * s[4] + 0.5 / 0.087
                yaw_now = np.arctan2(d.xmat[1, 3], d.xmat[1, 0])
                w_corr = np.clip(3.0 * (0.0 - yaw_now), -4.0, 4.0)
                a = np.array([0.0, .8, -1.5, v - w_corr, 0.0, .8, -1.5, v + w_corr], dtype=float)
            elif src in ('D43', 'Dfixed', 'C43'):
                a = L.control(i, measured, 'C')
                if 71 <= i < 119:
                    xs.append(L.obs(d, prev, peak, support, True, s))
                    h = torch.from_numpy(np.stack((xs[:1] * 9 + xs)[-10:]))
                    act = frozen(h, i - 71).numpy()
                    bend = .55 * act[0] * bs + fb
                    a[[1, 5]] = .8 + bend / 2
                    a[[2, 6]] = -1.5 - bend
                    prev = act[0]
                if 119 <= i < 139:
                    bend = (.55 * prev * bs + fb) * (1 - (i - 119) / 20)
                    a[[1, 5]] = .8 + bend / 2
                    a[[2, 6]] = -1.5 - bend
                if drv is not None and 30 <= i < 120:
                    drv(i, d, measured, a)
                if touched:
                    yaw_now = np.arctan2(d.xmat[1, 3], d.xmat[1, 0])
                    w_corr = np.clip(yk * (np.deg2rad(yt) - yaw_now), -8.0, 8.0)
                    a[3] -= w_corr
                    a[7] += w_corr
            else:
                stage = 'A' if src == 'A3' else 'B'
                a = L.control(i, measured, stage)
                if 71 <= i < 119:
                    xs.append(L.obs(d, prev, peak, support, False, s))
                    h = torch.from_numpy(np.stack((xs[:1] * 9 + xs)[-10:]))
                    u = pol_st(h, i - 71).numpy()
                    bend = .55 * u[0] * sbs + sfb
                    a[[1, 5]] = .8 + bend / 2
                    a[[2, 6]] = -1.5 - bend
                    prev = u[0]
                if 119 <= i < 139:
                    bend = (.55 * prev * sbs + sfb) * (1 - (i - 119) / 20)
                    a[[1, 5]] = .8 + bend / 2
                    a[[2, 6]] = -1.5 - bend
                if touched and src == 'B':
                    yaw_now = np.arctan2(d.xmat[1, 3], d.xmat[1, 0])
                    w_corr = np.clip(3.0 * (0.0 - yaw_now), -6.0, 6.0)
                    a[3] -= w_corr
                    a[7] += w_corr

            a[[3, 7]] = np.clip(a[[3, 7]], -30.0, 30.0)
            a[[0, 1, 2, 4, 5, 6]] = np.clip(a[[0, 1, 2, 4, 5, 6]],
                                            m.jnt_range[[1, 2, 3, 5, 6, 7], 0], m.jnt_range[[1, 2, 3, 5, 6, 7], 1])
            u_cmd_list.append(a.copy())
            d.ctrl[:] = a
            poses.append(d.qpos.copy())
            rows, info, sub_loads, sub_taus, sub_q, sub_dq = _physics_window(
                m, d, feet_ids, yaw0, leg_low, leg_high, jlim8, record_tau=True)
            trace.extend(rows)
            leg_sat_tot += info['leg_sat_sub']
            whl_sat_tot += info['whl_sat_sub']
            sub_taus_all.append(sub_taus)
            sub_q_all.append(sub_q)
            sub_dq_all.append(sub_dq)
            loads_list.append(sub_loads)
            qpos_b.append(d.qpos.copy())
            qvel_b.append(d.qvel.copy())
            peak = float((sub_loads[:, 0] + sub_loads[:, 1]).max())
            support = float(((sub_loads[:, 0] >= 5) & (sub_loads[:, 1] >= 5)).mean())
            if not touched and i >= 65 and (sub_loads[-1] >= 5).any() and float(sub_loads[-1].min()) >= 5:
                touched = True
            L_run = i + 1
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                nonfinite = True
                break
        tr = np.asarray(trace, dtype=np.float64)
        return dict(trace=tr, u_phys=np.asarray(u_cmd_list), nonfinite=nonfinite, steps_run=L_run,
                    sub_taus=np.asarray(sub_taus_all), sub_q=np.asarray(sub_q_all), sub_dq=np.asarray(sub_dq_all),
                    loads_sub=np.asarray(loads_list), poses=np.asarray(poses),
                    leg_sat_rate=leg_sat_tot / max(1, L_run * 60), wheel_sat_rate=whl_sat_tot / max(1, L_run * 20),
                    qpos_b=np.asarray(qpos_b), qvel_b=np.asarray(qvel_b))
