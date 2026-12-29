"""J94 3.1 参考库采集、逆 PD 迁移误差报告、固定 PD 重采正例库与 80/20 轨迹切分。"""
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import mujoco as mj

import methods.landing as L
from methods.j93 import Driver, Launch
from methods.j92 import Actor as J92Actor
from methods.j94.sim import (
    build_fixed_model, build_variable_model, FixedPDTeacher, inverse_pd_norm_target,
    run_j93_legacy, _first_liftoff_ctrl, _first_touch_ctrl,
)
from methods.j94.scoring import score_strict, score_j92_compat
from methods.j94.observation import ActionMap, NOISE_HW_NP, SCALE_NP
from methods.j94.state import build_state_np, build_initial_state_np, leg_fk_body_torch, S_DIM, S_LEGQ, S_GRAV, S_VEL, S_OMEGA, S_YAW

LEG_JOINT_IDS = [1, 2, 3, 5, 6, 7]
KP_FIXED8 = np.array([600.0, 400.0, 400.0, 0.6] * 2, dtype=np.float64)
KD_FIXED8 = np.array([8.0, 8.0, 8.0, 0.6] * 2, dtype=np.float64)


def condition_rng(seed, group_name, i):
    group_tag = sum(ord(c) * (k + 1) for k, c in enumerate(group_name))
    s1, s2, s3 = np.random.SeedSequence([seed, group_tag, i]).spawn(3)
    r1, r2, r3 = np.random.default_rng(s1), np.random.default_rng(s2), np.random.default_rng(s3)
    mu = float(r1.uniform(0.9, 1.1))
    noisy = bool(r2.random() < 0.5)
    noise_u24 = r2.uniform(-1.0, 1.0, (150, 24)) if noisy else None
    noise_u36 = r3.uniform(-1.0, 1.0, (151, 36)) if noisy else None
    return mu, noisy, noise_u24, noise_u36


# ---------------------------------------------------------------------------
# Worker globals (fork-safe, built once per worker)
# ---------------------------------------------------------------------------
_WM_VAR = None
_WM_FIX = None
_LEGACY_CACHE = {}
_TEACHER_CACHE = {}


def _worker_init():
    global _WM_VAR, _WM_FIX
    torch.set_num_threads(1)
    np.random.seed(os.getpid() % 100000)
    _WM_VAR = build_variable_model()
    _WM_FIX = build_fixed_model()


def _get_legacy_objects(src):
    if src in _LEGACY_CACHE:
        return _LEGACY_CACHE[src]
    if src == 'D43':
        saved = torch.load('experiments/J93-43/120.pt', map_location='cpu', weights_only=True)
        frozen = __import__('methods.j93', fromlist=['landing']).landing('experiments/J92C-44/95.pt')
        la = Launch(saved['actor']['ref'])
        la.load_state_dict(saved['actor'])
        la.eval()
        drv = Driver(la, reference=la.ref.numpy(), brake=True, boost=True)
        stage = 'C'
    elif src == 'Dfixed':
        frozen = __import__('methods.j93', fromlist=['landing']).landing('experiments/J92C-44/95.pt')
        drv = Driver(None, reference=None, brake=True, boost=True)
        stage = 'C'
    elif src == 'C43':
        saved = torch.load('experiments/J93-43/120.pt', map_location='cpu', weights_only=True)
        frozen = __import__('methods.j93', fromlist=['landing']).landing('experiments/J92C-44/95.pt')
        la = Launch(saved['actor']['ref'])
        la.load_state_dict(saved['actor'])
        la.eval()
        drv = Driver(la, reference=None, brake=True, boost=False)
        stage = 'C'
    elif src in ('A3', 'B'):
        path = 'experiments/J92A3-43/5.pt' if src == 'A3' else 'experiments/J92B-43/5.pt'
        sd = torch.load(path, map_location='cpu', weights_only=True)
        pol = J92Actor(False, False)
        pol.load_state_dict(sd['actor'])
        pol.eval()
        frozen = pol
        drv = None
        stage = sd['stage']
    _LEGACY_CACHE[src] = (frozen, drv, stage)
    return _LEGACY_CACHE[src]


def collect_one_raw(task):
    src, seed, i = task
    mu, noisy, noise_u24, _ = condition_rng(seed, 'raw_' + src, i)
    if src == 'walk':
        return None  # walk raw collected directly on fixed PD in collect_one_fixed
    frozen, drv, stage = _get_legacy_objects(src)
    out = run_j93_legacy(_WM_VAR, frozen, driver=drv, stage=stage, mu=mu,
                         sensor_u=noise_u24 if noisy else None, soft=True, blend=True,
                         stop_on_fall=False, truth_used=True)
    ex = out['extra']
    return dict(
        src=src, index=i, mu=mu, noisy=noisy, variable_gain=True,
        u_phys=ex['u_phys'].astype(np.float32), kp=ex['kp_per_step'].astype(np.float32),
        kd=ex['kd_per_step'].astype(np.float32),
        sub_taus=ex['sub_taus'].astype(np.float32), sub_q=ex['sub_q'].astype(np.float32),
        sub_dq=ex['sub_dq'].astype(np.float32), qpos_b=ex['qpos_b'].astype(np.float32),
        qvel_b=ex['qvel_b'].astype(np.float32), trace=out['trace'].astype(np.float32),
        j92_pass=bool(out['j92'].get('passed', False)), j92_landing=bool(out['j92'].get('landing', False)),
        strict_pass=bool(out['strict'].get('passed', False)), strict_landing=bool(out['strict'].get('landing', False)),
        peak_N=float(out['j92'].get('peak_N', np.nan)), flight_ms=float(out['j92'].get('flight_ms', 0)),
        air_deg=float(out['j92'].get('air_deg', np.nan)), heading=float(out['j92'].get('heading', np.nan)),
        nonwheel_max_N=float(ex['nonwheel_max_N']), leg_sat_rate=float(ex['leg_sat_rate']),
        wheel_sat_rate=float(ex['wheel_sat_rate']), joint_oob_max_rad=float(ex['joint_oob_max_rad']),
        truth_used=True, manual_timing=True,
    )


def states_obs_ref_from_qpos(model, qpos_b, qvel_b, u_exec_norm, loads_sub, speed_mps, noise_u36=None):
    L = len(u_exec_norm)
    d = mj.MjData(model)
    lm_all = np.zeros((L + 1, 2), dtype=np.float32)
    sp_all = np.zeros((L + 1, 2), dtype=np.float32)
    af_all = np.zeros(L + 1, dtype=np.float32)
    ev_all = np.zeros(L + 1, dtype=np.float32)
    ld_all = np.zeros(L + 1, dtype=np.float32)
    ever = 0.0
    landed = 0.0
    sup_once = False
    for k in range(L + 1):
        d.qpos[:] = qpos_b[k]
        d.qvel[:] = qvel_b[k]
        mj.mj_forward(model, d)
        if k >= 1:
            Lk = loads_sub[k - 1]
            sup = Lk >= 5.0
            air = (Lk[:, 0] < 5.0) & (Lk[:, 1] < 5.0)
            af = float(air.mean())
            if sup.all(axis=1).any():
                sup_once = True
            if sup_once and af >= 0.5:
                ever = 1.0
            if ever > 0.5 and sup.any():
                landed = 1.0
            lm_all[k] = Lk.mean(axis=0) / 1000.0
            sp_all[k] = sup.mean(axis=0)
            af_all[k] = af
            ev_all[k] = ever
            ld_all[k] = landed
        uq4 = [u_exec_norm[k - 1 - off] if k - 1 - off >= 0 else np.zeros(8) for off in range(4)]
        s = np.zeros(S_DIM, dtype=np.float32)
        R = d.xmat[1].reshape(3, 3)
        s[0:4] = d.qpos[3:7] / np.linalg.norm(d.qpos[3:7])
        s[4:7] = -R[2]
        s[7:10] = d.qvel[:3]
        s[10:13] = d.qvel[3:6]
        s[13] = d.qpos[2]
        s[14:20] = d.qpos[[7, 8, 9, 11, 12, 13]]
        s[20:28] = d.qvel[6:14]
        s[28:60] = np.concatenate(uq4)
        s[60:62] = lm_all[k]
        s[62:64] = sp_all[k]
        s[64] = af_all[k]
        s[65] = ev_all[k]
        s[66] = ld_all[k]
        if k == 0:
            yaw_abs_list = [float(np.arctan2(d.xmat[1, 3], d.xmat[1, 0]))]
            s_rows = [s.copy()]
        else:
            yaw_abs_list.append(float(np.arctan2(d.xmat[1, 3], d.xmat[1, 0])))
            s_rows.append(s.copy())
    yaw_unw = np.degrees(np.unwrap(np.asarray(yaw_abs_list) - yaw_abs_list[0]))
    s_arr = np.stack(s_rows)
    s_arr[:, S_YAW] = np.radians(yaw_unw)
    obs_arr = np.zeros((L + 1, 36), dtype=np.float32)
    ref_arr = np.zeros((L + 1, 18), dtype=np.float32)
    s_t = torch.from_numpy(s_arr)
    for k in range(L + 1):
        d.qpos[:] = qpos_b[k]
        d.qvel[:] = qvel_b[k]
        mj.mj_forward(model, d)
        last_u = u_exec_norm[k - 1] if k > 0 else np.zeros(8)
        nu = noise_u36[k] if noise_u36 is not None else None
        obs_arr[k] = __import__('methods.j94.observation', fromlist=['build_frame_np']).build_frame_np(
            d, last_u, speed_cmd=speed_mps, noise_u=nu, gyro_bias_z=0.0, step_idx=k)
        R = d.xmat[1].reshape(3, 3)
        # foot positions in body frame via exact torch FK (verified <5e-8 m vs MuJoCo)
        fpos_t = leg_fk_body_torch(s_t[k:k + 1, S_LEGQ])[0].numpy()
        ref_arr[k] = np.concatenate([[d.qpos[2], np.sin(s_arr[k, S_YAW]), np.cos(s_arr[k, S_YAW])],
                                     -R[2], d.qvel[:3], d.qvel[3:6], fpos_t]).astype(np.float32)
    return s_arr, obs_arr, ref_arr


def collect_one_fixed(task):
    src, seed, i = task
    mu, noisy, _, noise_u36 = condition_rng(seed, 'raw_' + src, i)
    if src not in _TEACHER_CACHE:
        _TEACHER_CACHE[src] = FixedPDTeacher(src)
    teacher = _TEACHER_CACHE[src]
    out = teacher.rollout(_WM_FIX, mu=mu, noise_u24=None)  # privileged offline teacher feedback on true state
    from methods.j94.observation import compute_action_bounds
    ac, ah, _, _ = compute_action_bounds(_WM_FIX)
    u_phys = out['u_phys']
    u_exec_norm = np.clip((u_phys - ac) / ah, -1.0, 1.0).astype(np.float32)
    sub_q, sub_dq, sub_tau = out['sub_q'], out['sub_dq'], out['sub_taus']
    T = out['steps_run']
    kp_per_step = np.broadcast_to(KP_FIXED8, (T, 8)).copy()
    u_bc, sat_mask, _ = inverse_pd_norm_target(_WM_FIX, sub_q, sub_dq, sub_tau, kp_per_step,
                                               kd_per_step=np.broadcast_to(KD_FIXED8, (T, 8)), amap_center=ac, amap_half=ah)
    sat_w = np.where(sat_mask, 0.25, 1.0).astype(np.float32)
    L_run = u_exec_norm.shape[0]
    loads_sub = out['loads_sub']
    s_arr, obs_clean, ref_arr = states_obs_ref_from_qpos(_WM_FIX, out['qpos_b'][:L_run + 1], out['qvel_b'][:L_run + 1],
                                                         u_exec_norm, loads_sub, 0.5, noise_u36=None)
    # build noisy obs separately for BC student observations
    if noise_u36 is not None:
        # reconstruct noisy obs from clean physical (clean = phys*scale where phys clipped already approx linear except wheel pos)
        # recompute directly via build_frame_np from saved qpos/qvel for exact noise-before-scale
        import mujoco as _mj
        from methods.j94.observation import build_frame_np as _bfn
        d2 = _mj.MjData(_WM_FIX)
        obs_arr = np.zeros_like(obs_clean)
        for k in range(L_run + 1):
            d2.qpos[:] = out['qpos_b'][k]; d2.qvel[:] = out['qvel_b'][k]
            _mj.mj_forward(_WM_FIX, d2)
            lu = u_exec_norm[k - 1] if k > 0 else np.zeros(8)
            obs_arr[k] = _bfn(d2, lu, speed_cmd=0.5, noise_u=noise_u36[k], gyro_bias_z=0.0, step_idx=k)
        obs_noisy = obs_arr.astype(np.float32)
    else:
        obs_noisy = obs_clean
    tr = out['trace']
    stage = 'A' if src == 'A3' else ('B' if src == 'B' else 'C')
    j92 = L.score(tr[:, :8].copy(), stage) if stage != 'C' else score_j92_compat(tr)
    tdeg = 90.0 if src in ('D43', 'Dfixed', 'C43') else 0.0
    spd = 0.0 if src == 'A3' else 0.5
    st = score_strict(tr, target_deg=tdeg, straight=(abs(tdeg) < 1e-6), yaw0=float(tr[0, 4]))
    if src == 'walk':
        # no-jump verification: max continuous bilateral air after initial 100ms < 100ms, continuous forward & load
        air = (tr[:, 0] < 5.0) & (tr[:, 1] < 5.0)
        from methods.landing import spans
        max_air_ms = max([(j - i2) * 2.0 for i2, j in spans(air) if i2 >= 50], default=0.0)
        vx_late = float(np.mean(tr[-1000:, 8]))
        zmin, upmin = float(tr[:, 2].min()), float(tr[:, 5].min())
        pos_ok = bool(zmin > 0.25 and upmin > 0.7 and vx_late > 0.3 and max_air_ms < 100.0)
        j92p = pos_ok
    else:
        max_air_ms = None
        pos_ok = bool(j92.get('passed', False) and st['landing'] and st['bilateral_reflow_strict'])

    return dict(
        src=src, index=i, mu=mu, noisy=noisy, fixed_pd=True, L=L_run,
        s=s_arr, obs_clean=obs_clean, obs_noisy=obs_noisy, ref_b=ref_arr,
        u_exec=u_exec_norm, u_bc=u_bc, sat_w=sat_w, sat_frac=float(sat_mask.mean()),
        loads_sub=loads_sub.astype(np.float32), u_phys=u_phys.astype(np.float32),
        liftoff_step=_first_liftoff_ctrl(loads_sub), touch_step=_first_touch_ctrl(loads_sub),
        j92_pass=bool(j92.get('passed', False)), strict_pass=bool(st['passed']),
        strict_landing=bool(st['landing']), biref=int(st.get('bilateral_reflow_intervals', -1)),
        positive=pos_ok, target_deg=tdeg, speed_mps=spd,
        peak_N=float(st.get('peak_N', np.nan)), flight_ms=float(st.get('flight_ms', 0)),
        air_deg=float(st.get('air_deg', np.nan)), heading=float(j92.get('heading', np.nan)) if j92.get('heading') is not None else float(st.get('final_deg', np.nan)),
        vx_late=float(np.mean(tr[-1000:, 8])), nonwheel_max_N=float(np.max(tr[:, 9])),
        max_air_ms_walk=max_air_ms if max_air_ms is not None else -1.0,
    )


def _ol_replay_worker(ep_args):
    from methods.j94.observation import compute_action_bounds
    from methods.j94.sim import contact_force_split, make_trace_row
    src, e = ep_args
    m_loc = build_fixed_model()
    m_loc.geom_friction[:, 0] = float(e['mu'])
    d = mj.MjData(m_loc)
    L.reset(m_loc, d)
    ac_l, ah_l, _, _ = compute_action_bounds(m_loc)
    T = len(e['u_phys'])
    ue, _, _ = inverse_pd_norm_target(m_loc, e['sub_q'], e['sub_dq'], e['sub_taus'], e['kp'],
                                      kd_per_step=e['kd'], amap_center=ac_l, amap_half=ah_l)
    trace = []
    feet_ids = [m_loc.body(s + '_foot').id for s in ('FL', 'FR')]
    yaw0 = float(np.arctan2(d.xmat[1, 3], d.xmat[1, 0]))
    for k in range(min(150, T)):
        d.ctrl[:] = ue[k] * ah_l + ac_l
        for _ in range(10):
            mj.mj_step(m_loc, d)
            fl, fr, nw = contact_force_split(m_loc, d, feet_ids)
            trace.append(make_trace_row(m_loc, d, yaw0, fl, fr, nw))
        mj.mj_forward(m_loc, d)
    tr = np.asarray(trace)
    stg = 'A' if src == 'A3' else ('B' if src == 'B' else 'C')
    j92s = L.score(tr[:, :8], stg)
    return src, bool(j92s['passed'])


def run_collection(out_dir, seed=94101, workers=24):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    out = Path(out_dir)
    (out / 'raw').mkdir(parents=True, exist_ok=True)
    (out / 'fixed').mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    counts = {'D43': 256, 'Dfixed': 256, 'C43': 256, 'A3': 128, 'B': 128}

    ctx = mp.get_context('fork')
    raw_jobs = [(src, seed, i) for src, n in counts.items() for i in range(n)]
    raw_paths = {src: out / 'raw' / f'{src}.npz' for src in counts}
    if all(p.exists() for p in raw_paths.values()):
        raw_by_src = {src: np.load(str(raw_paths[src]), allow_pickle=True)['eps'].tolist() for src in counts}
    else:
        with ctx.Pool(workers, initializer=_worker_init) as pool:
            raw_res = pool.map(collect_one_raw, raw_jobs, chunksize=8)
        raw_by_src = {src: [] for src in counts}
        for r in raw_res:
            raw_by_src[r['src']].append(r)
    for src, lst in raw_by_src.items():
        np.savez_compressed(out / 'raw' / f'{src}.npz', eps=np.array(lst, dtype=object))
        print(f'raw {src}: n={len(lst)} j92_pass={sum(x["j92_pass"] for x in lst)} strict_pass={sum(x["strict_pass"] for x in lst)}', flush=True)

    # 2. fixed-PD re-simulated episodes (all 6 sources, including 256 walk)
    fixed_counts = dict(counts)
    fixed_counts['walk'] = 256
    fix_jobs = [(src, seed, i) for src, n in fixed_counts.items() for i in range(n)]
    fix_paths = {src: out / 'fixed' / f'{src}.npz' for src in fixed_counts}
    if all(p.exists() for p in fix_paths.values()):
        fix_by_src = {src: np.load(str(fix_paths[src]), allow_pickle=True)['eps'].tolist() for src in fixed_counts}
    else:
        with ctx.Pool(workers, initializer=_worker_init) as pool:
            fix_res = pool.map(collect_one_fixed, fix_jobs, chunksize=8)
        fix_by_src = {src: [] for src in fixed_counts}
        for r in fix_res:
            fix_by_src[r['src']].append(r)
    for src, lst in fix_by_src.items():
        np.savez_compressed(out / 'fixed' / f'{src}.npz', eps=np.array(lst, dtype=object))
        print(f'fixed {src}: n={len(lst)} pos={sum(x["positive"] for x in lst)} strict_land={sum(x["strict_landing"] for x in lst)} sat={np.mean([x["sat_frac"] for x in lst]):.3f}', flush=True)

    # 3. inverse-PD transfer diagnostic on raw variable-gain episodes
    m_fix = build_fixed_model()
    from methods.j94.observation import compute_action_bounds
    ac, ah, _, _ = compute_action_bounds(m_fix)
    transfer_report = {}
    pool_jobs = []
    rng = np.random.default_rng(seed)
    onestep_details = {}
    for src in ('D43', 'Dfixed', 'C43', 'A3', 'B'):
        lst = raw_by_src[src]
        sat_fracs, w_means = [], []
        leg_sat_ep, whl_sat_ep = [], []
        for e in lst:
            T = len(e['u_phys'])
            _, sat_mask, _ = inverse_pd_norm_target(m_fix, e['sub_q'], e['sub_dq'], e['sub_taus'],
                                                    e['kp'], kd_per_step=e['kd'], amap_center=ac, amap_half=ah)
            sat_fracs.append(float(sat_mask.mean()))
            leg_sat_ep.append(float(sat_mask[:, [0, 1, 2, 4, 5, 6]].mean()))
            whl_sat_ep.append(float(sat_mask[:, [3, 7]].mean()))
        # one-step fixed-PD verification from exact recorded boundary states on 64 episodes x 8 steps
        q_errs, w_errs, tau_errs_eq, tau_errs_raw = [], [], [], []
        sample_eps = lst[:64]
        for e in sample_eps:
            u_eq_list = []
            for t in range(10, 120, 15):
                q_s = e['sub_q'][t:t + 1]; dq_s = e['sub_dq'][t:t + 1]; tau_s = e['sub_taus'][t:t + 1]
                ue, _, _ = inverse_pd_norm_target(m_fix, q_s, dq_s, tau_s, e['kp'][t:t + 1],
                                                  kd_per_step=e['kd'][t:t + 1], amap_center=ac, amap_half=ah)
                ctrl_eq = ue[0] * ah + ac
                ctrl_raw = e['u_phys'][t]
                for ctrl_test, is_eq in ((ctrl_eq, True), (ctrl_raw, False)):
                    m_fix.geom_friction[:, 0] = float(e['mu'])
                    d = mj.MjData(m_fix)
                    d.qpos[:] = e['qpos_b'][t]; d.qvel[:] = e['qvel_b'][t]
                    mj.mj_forward(m_fix, d)
                    d.ctrl[:] = ctrl_test
                    taus = []
                    for _ in range(10):
                        mj.mj_step(m_fix, d)
                        taus.append(d.actuator_force.copy())
                    q_next_true = e['qpos_b'][t + 1][7:15]
                    w_next_true = e['qvel_b'][t + 1][[9, 13]]
                    leg_idx = [0, 1, 2, 4, 5, 6]
                    if is_eq:
                        q_errs.append(np.abs(d.qpos[7:15][leg_idx] - q_next_true[leg_idx]))
                        w_errs.append(np.abs(d.qvel[[9, 13]] - w_next_true))
                        tau_errs_eq.append(np.abs(np.mean(taus, axis=0) - e['sub_taus'][t].mean(axis=0)))
                    else:
                        tau_errs_raw.append(np.abs(np.mean(taus, axis=0) - e['sub_taus'][t].mean(axis=0)))
        transfer_report[src] = dict(
            n_raw_episodes=len(lst),
            raw_j92_pass_rate=float(np.mean([e['j92_pass'] for e in lst])),
            inverse_pd_target_sat_frac_mean=float(np.mean(sat_fracs)),
            inverse_pd_leg_sat_frac_mean=float(np.mean(leg_sat_ep)),
            inverse_pd_wheel_sat_frac_mean=float(np.mean(whl_sat_ep)),
            one_step_checks=len(q_errs),
            one_step_leg_q_err_mae_rad=float(np.mean(np.concatenate(q_errs))),
            one_step_wheel_dq_err_mae=float(np.mean(np.concatenate(w_errs))),
            one_step_tau_mae_Nm_eq=float(np.mean(np.concatenate(tau_errs_eq))),
            one_step_tau_mae_Nm_raw_cmd=float(np.mean(np.concatenate(tau_errs_raw))),
        )
    # open-loop fixed-PD replay of inverse-PD targets for 32 episodes per source
    openloop_stats = {}
    ol_jobs = [(src, raw_by_src[src][k]) for src in ('D43', 'Dfixed', 'C43', 'A3', 'B') for k in range(32)]
    with ctx.Pool(workers, initializer=_worker_init) as pool:
        ol_res = pool.map(_ol_replay_worker, ol_jobs)
    for src in ('D43', 'Dfixed', 'C43', 'A3', 'B'):
        sub = [r[1] for r in ol_res if r[0] == src]
        openloop_stats[src] = dict(n=len(sub), j92_pass_rate=float(np.mean(sub)))

    # 4. trajectory-level 80/20 split on fixed-PD demonstration library (seed 94101)
    rng_split = np.random.default_rng(seed)
    split = {'train_indices': {}, 'val_indices': {}}
    for src, lst in fix_by_src.items():
        n = len(lst)
        perm = rng_split.permutation(n)
        n_tr = int(round(0.8 * n))
        split['train_indices'][src] = sorted(int(x) for x in perm[:n_tr])
        split['val_indices'][src] = sorted(int(x) for x in perm[n_tr:])
        tr_pos = sum(lst[k]['positive'] for k in split['train_indices'][src])
        va_pos = sum(lst[k]['positive'] for k in split['val_indices'][src])
        transfer_report.setdefault('_positive_counts', {})[src] = dict(
            total_pos=int(sum(e['positive'] for e in lst)), train_pos=int(tr_pos), val_pos=int(va_pos), n_total=n)

    summary = dict(seed=seed, elapsed_s=time.time() - t0, total_raw_episodes=len(raw_jobs) + 256,
                   total_fixed_pd_episodes=len(fix_jobs), transfer=transfer_report,
                   openloop_inverse_pd_fixed_pd_replay=openloop_stats,
                   teacher_notes='Offline fixed-PD closed-loop teacher re-simulation on target fixed PD produces transitions; privileged teacher never enters J94 policy.')
    (out / 'split.json').write_text(json.dumps(split, indent=2))
    (out / 'dataset_summary.json').write_text(json.dumps(summary, indent=2))
    return summary, fix_by_src
