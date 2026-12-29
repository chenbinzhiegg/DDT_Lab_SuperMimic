"""BC 预热（2000 批 ×128，nominal go）与世界模型预训练 + 留出精度门禁（§8.4）。"""
import time
import numpy as np
import torch
from torch.nn import functional as F

from methods.j94.observation import WHITELIST_IDX, NOISE_HW_NP, SCALE_NP, ActionMap
from methods.j94.state import S_YAW, S_VEL, S_DIM, wrap_pi_np
from methods.j94.policy import export_task_inference
from methods.j94.world_model import WorldModel, wm_window_loss
from methods.j94.replay import ReplayBuffer
from pathlib import Path

GO_NOMINAL_STEP = 26  # 520 ms nominal go


class BCPool:
    def __init__(self, fix_dir, split_json, max_hist_cache=True):
        self.fix_dir = Path(fix_dir)
        self.split = __import__('json').loads(Path(split_json).read_text())
        self.pools = {'walk': [], 'jump90': [], 'A3': [], 'B': []}
        self.val_pools = {'walk': [], 'jump90': [], 'A3': [], 'B': []}
        for src in ('D43', 'Dfixed', 'C43', 'A3', 'B', 'walk'):
            eps = np.load(str(self.fix_dir / f'{src}.npz'), allow_pickle=True)['eps'].tolist()
            tr_idx = set(self.split['train_indices'][src])
            va_idx = set(self.split['val_indices'][src])
            for e in eps:
                key = 'walk' if src == 'walk' else ('A3' if src == 'A3' else ('B' if src == 'B' else 'jump90'))
                if e['positive'] and e['index'] in tr_idx:
                    self.pools[key].append(self._prep(e, src))
                if e['positive'] and e['index'] in va_idx:
                    self.val_pools[key].append(self._prep(e, src))

    def _prep(self, e, src):
        obs = e['obs_noisy']
        L = obs.shape[0] - 1
        obs_w = obs[:, WHITELIST_IDX].astype(np.float32)
        # yaw estimator integrated with same formula as step_cstate on obs frames 0..k
        gyro = obs[:, 0:3] / 0.25
        grav = obs[:, 3:6]
        up = -grav / (np.linalg.norm(grav, axis=-1, keepdims=True) + 1e-8)
        step_yaw = 0.02 * np.sum(gyro * up, axis=-1)
        # yaw_est used for intent at step k = cumulative up to frame k (cstate yaw 0 + current obs k update)
        ye_intent = np.cumsum(step_yaw[:L + 1]).astype(np.float32)
        t = np.arange(L)
        if e['target_deg'] == 90.0 or src in ('A3', 'B'):
            go_during = (t >= GO_NOMINAL_STEP).astype(np.float32)
        else:
            go_during = np.zeros(L, dtype=np.float32)
        target_rad = float(np.deg2rad(e['target_deg']))
        speed = float(e['speed_mps'])
        sin_c = np.sin(target_rad - ye_intent[:L])
        cos_c = np.cos(target_rad - ye_intent[:L])
        intent = np.stack([np.full(L, speed, dtype=np.float32), sin_c.astype(np.float32),
                           cos_c.astype(np.float32), go_during], axis=-1)
        # entering latch for replay imagination prefix rebuild (latch before external go at step k)
        go_enter = np.zeros(L, dtype=np.float32)
        if len(go_during) > 1:
            go_enter[1:] = go_during[:-1]
        t_idx = np.arange(L)
        idx_hist = np.clip(t_idx[:, None] + np.arange(-9, 1)[None, :], 0, L)
        hist_w_all = obs_w[idx_hist]  # (L,10,31)
        idx_ref = np.clip(t_idx[:, None] + 1 + np.arange(10)[None, :], 0, L)
        ref_fut_all = e['ref_b'][idx_ref].astype(np.float32)
        return dict(
            hist_w_all=hist_w_all, intent=intent, ref_fut_all=ref_fut_all,
            u_bc=e['u_exec'], sat_w=e['sat_w'], L=L, src=src, u_bc_invpd=e['u_bc'],
            # fields for building a ReplayBuffer episode for WM pretrain if needed
            ep_obj=e, go_enter=go_enter,
        )

    def sample_bc_batch(self, rng, batch=128, pools=None):
        pools = self.pools if pools is None else pools
        n_walk = int(round(batch * 0.25))
        n_90 = int(round(batch * 0.50))
        n_a3 = (batch - n_walk - n_90) // 2
        n_b = batch - n_walk - n_90 - n_a3
        spec = [('walk', n_walk), ('jump90', n_90), ('A3', n_a3), ('B', n_b)]
        hw, intent, rfut, u_t, w_t = [], [], [], [], []
        for key, n in spec:
            pool = pools[key]
            for _ in range(n):
                item = pool[int(rng.integers(0, len(pool)))]
                L = item['L']
                t = int(rng.integers(0, L))
                hw.append(item['hist_w_all'][t])
                intent.append(item['intent'][t])
                rfut.append(item['ref_fut_all'][t])
                u_t.append(item['u_bc'][t])
                w_t.append(item['sat_w'][t])
        return (np.stack(hw), np.stack(intent), np.stack(rfut), np.stack(u_t), np.stack(w_t))


def run_prewarm(policy, action_center, action_half, pool, seed, device='cuda', steps=2000, batch=128,
                out_dir=None, log_every=250):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    dev = device
    policy.to(dev)
    opt = torch.optim.Adam(list(policy.task_encoder.parameters()) + list(policy.ref_encoder.parameters())
                           + list(policy.decoder.parameters()), lr=2e-4)
    t0 = time.time()
    history = []
    for it in range(1, steps + 1):
        hw, intent, rfut, u_t, w_t = pool.sample_bc_batch(rng, batch)
        hw_t = torch.from_numpy(hw).to(dev)
        in_t = torch.from_numpy(intent).to(dev)
        rf_t = torch.from_numpy(rfut).to(dev)
        ut_t = torch.from_numpy(u_t).to(dev)
        wt_t = torch.from_numpy(w_t).to(dev)
        # GRU hidden state over the 10 history frames (from reset)
        h = torch.zeros(batch, policy.decoder.gru.hidden_size, device=dev)
        for j in range(9):
            h = policy.decoder.gru(hw_t[:, j, :], h)
        z_t = policy.task_encoder(in_t, hw_t)
        z_r = policy.ref_encoder(rf_t)
        u_task_hat, _ = policy.decoder(z_t, hw_t, h)
        u_ref_hat, _ = policy.decoder(z_r, hw_t, h)
        mse_task = (wt_t * (u_task_hat - ut_t).square()).mean()
        mse_ref = (wt_t * (u_ref_hat - ut_t).square()).mean()
        align = F.mse_loss(z_t, z_r.detach())
        loss = 0.5 * (mse_task + mse_ref) + 0.1 * align
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if it % log_every == 0 or it == steps:
            rec = dict(iter=it, loss=float(loss.detach()), mse_task=float(mse_task.detach()),
                       mse_ref=float(mse_ref.detach()), align=float(align.detach()), elapsed=time.time() - t0)
            history.append(rec)
            print(f'[prewarm seed {seed}] iter {it}/{steps} loss={rec["loss"]:.4f} task_mse={rec["mse_task"]:.4f} ref_mse={rec["mse_ref"]:.4f}', flush=True)

    # validation BC loss on held-out trajectory pools
    pool_v = pool.val_pools if isinstance(pool.val_pools, dict) else pool.val_pools
    vrng = np.random.default_rng(seed + 2000)
    # sample from val pools
    hw, intent, rfut, u_t, w_t = pool.sample_bc_batch(vrng, batch=512, pools=pool.val_pools)
    hw_t = torch.from_numpy(hw).to(dev); in_t = torch.from_numpy(intent).to(dev)
    rf_t = torch.from_numpy(rfut).to(dev); ut_t = torch.from_numpy(u_t).to(dev); wt_t = torch.from_numpy(w_t).to(dev)
    with torch.no_grad():
        h = torch.zeros(512, 64, device=dev)
        for j in range(9):
            h = policy.decoder.gru(hw_t[:, j, :], h)
        zt = policy.task_encoder(in_t, hw_t)
        zr = policy.ref_encoder(rf_t)
        uh, _ = policy.decoder(zt, hw_t, h)
        val_task_mse = float((wt_t * (uh - ut_t).square()).mean())
    policy.to('cpu').eval()
    res = dict(seed=seed, steps=steps, batch=batch, action_mse_weight_sat=0.25, action_mse_weight_normal=1.0, teacher_label='executed_normalized_target_on_fixed_pd', sat_weight_source='inverse_pd_torque_saturation_mask',
               latent_align_weight=0.1, nominal_go_ms=520.0, random_go_in_prewarm=False,
               bc_mix=dict(walk=0.25, jump90=0.50, A3=0.125, B=0.125),
               final_train=history[-1], val_task_mse=val_task_mse, history=history, elapsed_s=time.time() - t0)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(dict(policy_sd=policy.state_dict(), action_center=np.asarray(action_center),
                        action_half=np.asarray(action_half), seed=seed, prewarm_metrics=res), out / f'bc_seed{seed}.pt')
        inf = __import__('methods.j94.policy', fromlist=['export_task_inference']).export_task_inference(
            policy, action_center, action_half, str(out / f'bc_inf_seed{seed}.pt'))
        (out / f'prewarm_metrics_seed{seed}.json').write_text(__import__('json').dumps(res, indent=2))
    return res


def build_fixed_replay_episode(item_or_e, src):
    """Convert a fixed-PD demo dict from .npz into a ReplayBuffer-compatible transition episode."""
    e = item_or_e
    L = int(e['L'])
    loads = e['loads_sub']
    target_rad = float(np.deg2rad(e['target_deg']))
    speed = float(e['speed_mps'])
    # intent & go latch nominal for walk (0) vs jump (nominal 520ms)
    obs = e['obs_noisy']
    gyro = obs[:, 0:3] / 0.25
    grav = obs[:, 3:6]
    up = -grav / (np.linalg.norm(grav, axis=-1, keepdims=True) + 1e-8)
    step_yaw = 0.02 * np.sum(gyro * up, axis=-1)
    ye_intent = np.cumsum(step_yaw[:L + 1])
    t = np.arange(L)
    go_during = ((t >= GO_NOMINAL_STEP).astype(np.float32) if src != 'walk' else np.zeros(L, dtype=np.float32))
    intent = np.stack([np.full(L, speed, dtype=np.float32),
                       np.sin(target_rad - ye_intent[:L]).astype(np.float32),
                       np.cos(target_rad - ye_intent[:L]).astype(np.float32), go_during], axis=-1)
    go_enter = np.zeros(L, dtype=np.float32)
    go_enter[1:] = go_during[:-1]
    done = np.zeros(L, dtype=np.float32)
    trunc = np.ones(L, dtype=np.float32)
    if L < 150 or bool(e.get('nonfinite', False)):
        done[-1] = 1.0
        trunc[-1] = 0.0
    liftoff = e.get('liftoff_step') if src != 'walk' else None
    touch = e.get('touch_step') if src != 'walk' else None
    gs = GO_NOMINAL_STEP if src != 'walk' else None
    return dict(
        s=e['s'][:L + 1].astype(np.float32), u_wm=e['u_exec'].astype(np.float32),
        u_exec=e['u_exec'].astype(np.float32), u_policy=e['u_bc'].astype(np.float32),
        ctrl_sent=e['u_phys'].astype(np.float32), reward=np.zeros(L, dtype=np.float32),
        done=done, trunc=trunc, mu=float(e['mu']), intent=intent.astype(np.float32),
        target_rad=target_rad, speed_mps=speed, fixed_intent=False, loads_sub=loads.astype(np.float32),
        obs_cur=e['obs_noisy'][:L + 1].astype(np.float32), go_latch=go_enter,
        go_step=gs, liftoff_step=liftoff, touch_step=touch, ref_id=int(src == 'walk'),
        interface='task', no_go_mode=1.0 if src == 'walk' else 0.0,
        ref_b=e['ref_b'][:L + 1].astype(np.float32),
        trace_yaw_deg=np.degrees(np.unwrap(e['s'][:L + 1, 0] * 0)),  # unused placeholder kept tiny
    )


def compute_state_normalization(train_eps_rb):
    all_s = np.concatenate([ep['s'] for ep in train_eps_rb], axis=0)
    mean = all_s.mean(axis=0)
    std = all_s.std(axis=0)
    std[std < 1e-4] = 1.0
    return mean.astype(np.float32), std.astype(np.float32), len(all_s)


def pretrain_wm(wm, rb_train, device='cuda', steps=3000, batch=384, seed=42, log_every=500):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    wm.to(device).train()
    opt = torch.optim.Adam(wm.parameters(), lr=2e-4)
    t0 = time.time()
    last_info = None
    bucket_acc = np.zeros(4)
    for it in range(1, steps + 1):
        w = rb_train.sample_windows(batch=batch, horizon=8, rng=rng)
        bucket_acc[0] += w['bucket_counts']['uniform']
        bucket_acc[1] += w['bucket_counts']['liftoff']
        bucket_acc[2] += w['bucket_counts']['touchdown']
        bucket_acc[3] += w['bucket_counts']['fill_uniform']
        s0 = torch.from_numpy(w['s0']).to(device)
        u_seq = torch.from_numpy(w['u_seq']).to(device)
        ctx = torch.from_numpy(w['ctx']).to(device)
        ts = torch.from_numpy(w['target_s_seq']).to(device)
        ds = torch.from_numpy(w['done_seq']).to(device)
        ld = torch.from_numpy(w['loads_N_seq']).to(device)
        sp = torch.from_numpy(w['supp_frac_seq']).to(device)
        pk = torch.from_numpy(w['peak_N_seq']).to(device)
        loss, info, _ = wm_window_loss(wm, s0, u_seq, ctx, ts, ds, ld, sp, pk)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step()
        last_info = info
        if it % log_every == 0 or it == steps:
            print(f'[wm pretrain] iter {it}/{steps} state_mse={info["state_mse"]:.4f} term_bce={info["term_bce"]:.4f} '
                  f'sub_huber={info["sub_huber"]:.4f} peak_huber={info["peak_huber"]:.4f}', flush=True)
    wm.to('cpu').eval()
    return dict(steps=steps, batch=batch, last_info=last_info,
                realized_window_bucket_fractions=(bucket_acc / (steps * batch)).tolist(),
                elapsed_s=time.time() - t0)


def verify_wm_holdout(wm, fix_dir, split_json, device='cuda', horizon_max=32):
    """§8.4 留出集验证：1/8/32 步按阶段分桶误差、保持预测对比、首次触地时刻 MAE、接触±100ms 样本数。"""
    from methods.j94.world_model import wm_window_loss
    wm = wm.to(device).eval()
    split = __import__('json').loads(Path(split_json).read_text())
    val_eps_raw = []
    for src in ('D43', 'Dfixed', 'C43', 'A3', 'B', 'walk'):
        eps = np.load(str(Path(fix_dir) / f'{src}.npz'), allow_pickle=True)['eps'].tolist()
        for e in eps:
            if e['index'] in set(split['val_indices'][src]):
                val_eps_raw.append(build_fixed_replay_episode(e, src))
    # Also keep exact true touchdown from trace (substep 2ms resolution) for first-contact MAE
    # Recompute true touchdown interval directly from loads_sub substeps: first substep index after liftoff with either wheel >=5N
    val_rb = ReplayBuffer(capacity=10_000_000)
    true_td_sub = []  # global array indexed by local entry
    for ep in val_eps_raw:
        ls = ep['liftoff_step']
        ld = ep['loads_sub']  # (L,10,2)
        td_sub = None
        if ls is not None:
            # liftoff substeps before first touch: search from ls control step onwards (first contact could be slightly after ls)
            flat_air = (ld[ls:, :, 0] < 5.0) & (ld[ls:, :, 1] < 5.0) if False else None
            both_air = ((ld[ls:, :, 0] < 5.0) & (ld[ls:, :, 1] < 5.0))
            # first substep where any wheel >=5N after bilateral air observed
            seen_air = False
            for rel_c, Lc in enumerate(ld[ls:]):
                for s_sub in range(10):
                    if Lc[s_sub, 0] < 5.0 and Lc[s_sub, 1] < 5.0:
                        seen_air = True
                    elif seen_air:
                        td_sub = (ls + rel_c) * 10 + s_sub
                        break
                if td_sub is not None:
                    break
        local_idx = val_rb.next_ep_id
        true_td_sub.append(td_sub)
        val_rb.add_episode(ep)

    # sample validation windows by phase bucket for target step predictions
    rng = np.random.default_rng(94102)
    buckets = {'takeoff': [], 'flight': [], 'first_contact': [], 'recovery': []}
    for eid in val_rb.order:
        ep = val_rb.episodes[eid]
        L = ep['L']
        ls, ts = ep.get('liftoff_step'), ep.get('touch_step')
        if ls is not None and ts is not None:
            # window start t such that step-k targets fall in desired phases; use windows of 8 steps for phase tagging and 32 for long rollouts
            for t in range(0, L - horizon_max + 1):
                # tag bucket by midpoint or k-specific below: here sample clean starts per phase for k in (1,8,32)
                if ls - 2 <= t <= ls:
                    buckets['takeoff'].append((eid, t))
                elif ls < t and (ts is None or t < ts - 6):
                    buckets['flight'].append((eid, t))
                elif ts - 10 <= t <= ts - 1:
                    # t up to 10 steps before touchdown so t+1..t+8 covers contact
                    buckets['first_contact'].append((eid, t))
                if t >= ts + 8:
                    buckets['recovery'].append((eid, t))

    @torch.no_grad()
    def rollout_k(eid, t, k):
        ep = val_rb.episodes[eid]
        s = torch.from_numpy(ep['s'][t][None]).float().to(device)
        u = torch.from_numpy(ep['u_wm'][t:t + k][None]).float().to(device)
        ctx = torch.tensor([[(ep['mu'] - 1.0) * 10.0]], dtype=torch.float32, device=device)
        loads_true = torch.from_numpy(ep['loads_sub'][t:t + k]).float()
        pred_s, peak_p = [], []
        for j in range(k):
            s, _, aux = wm.step(s, u[:, j], ctx)
            pred_s.append(s.clone())
            peak_p.append(aux['peak_norm'])
        return torch.stack(pred_s, dim=1).cpu().numpy(), s.cpu().numpy()

    report = dict(horizon_buckets={}, counts_per_bucket={}, hold_comparison={})
    all_errs = {k: {b: dict(vz=[], angle=[], lload=[], rload=[], peak=[]) for b in buckets} for k in (1, 8, 32)}
    hold_errs = {k: {b: dict(vz=[], angle=[]) for b in buckets} for k in (1, 8, 32)}

    for bname, pool in buckets.items():
        report['counts_per_bucket'][bname] = len(pool)
        # sample up to 600 evenly spaced starts per bucket (or all if fewer)
        sel = [pool[i] for i in np.linspace(0, len(pool) - 1, min(len(pool), 600)).astype(int)] if pool else []
        for eid, t in sel:
            ep = val_rb.episodes[eid]
            s_true_seq = ep['s'][t + 1:t + horizon_max + 1]
            _, last_pred = rollout_k(eid, t, horizon_max)
            # get sequential predictions at steps 1, 8, 32 in one rollout
            s_t = torch.from_numpy(ep['s'][t][None]).float().to(device)
            u_seq = torch.from_numpy(ep['u_wm'][t:t + horizon_max][None]).float().to(device)
            ctx = torch.tensor([[(ep['mu'] - 1.0) * 10.0]], dtype=torch.float32, device=device)
            s_cur = s_t
            saved_pred = {}
            with torch.no_grad():
                for j in range(horizon_max):
                    s_cur, _, aux = wm.step(s_cur, u_seq[:, j], ctx)
                    if (j + 1) in (1, 8, 32):
                        saved_pred[j + 1] = (s_cur.cpu().numpy()[0], float(aux['peak_norm'].item()),
                                             aux['sub_loads'].cpu().numpy()[0].mean(axis=0) * 1000.0)
            for k in (1, 8, 32):
                if t + k > ep['L']:
                    continue
                p_s, p_peak, p_wheel_load = saved_pred[k]
                tr_s = s_true_seq[k - 1]
                ld_true = ep['loads_sub'][t + k - 1]
                e_vz = abs(float(p_s[S_VEL.start + 2]) - float(tr_s[S_VEL.start + 2]))
                e_ang = abs(float(np.degrees(wrap_pi_np(p_s[S_YAW] - tr_s[S_YAW]))))
                l_true, r_true = float(ld_true[:, 0].mean()), float(ld_true[:, 1].mean())
                # true peak in interval
                pk_true = float((ld_true[:, 0] + ld_true[:, 1]).max())
                all_errs[k][bname]['vz'].append(e_vz)
                all_errs[k][bname]['angle'].append(e_ang)
                all_errs[k][bname]['lload'].append(abs(float(p_wheel_load[0]) - l_true))
                all_errs[k][bname]['rload'].append(abs(float(p_wheel_load[1]) - r_true))
                all_errs[k][bname]['peak'].append(abs(p_peak * 1000.0 - pk_true))
                # hold persistence: state stays s_t
                hold_s = ep['s'][t]
                hold_errs[k][bname]['vz'].append(abs(float(hold_s[S_VEL.start + 2]) - float(tr_s[S_VEL.start + 2])))
                hold_errs[k][bname]['angle'].append(abs(float(np.degrees(wrap_pi_np(hold_s[S_YAW] - tr_s[S_YAW])))))

    for k in (1, 8, 32):
        report['horizon_buckets'][f'k{k}'] = {}
        for bname in buckets:
            d = all_errs[k][bname]
            report['horizon_buckets'][f'k{k}'][bname] = dict(
                n=len(d['vz']),
                vz_mae_mps=float(np.mean(d['vz'])) if d['vz'] else None,
                angle_mae_deg=float(np.mean(d['angle'])) if d['angle'] else None,
                left_load_mae_N=float(np.mean(d['lload'])) if d['lload'] else None,
                right_load_mae_N=float(np.mean(d['rload'])) if d['rload'] else None,
                peak_mae_N=float(np.mean(d['peak'])) if d['peak'] else None,
            )
        report['hold_comparison'][f'k{k}'] = {
            bname: dict(
                model_vz_mae=float(np.mean(all_errs[k][bname]['vz'])) if all_errs[k][bname]['vz'] else None,
                hold_vz_mae=float(np.mean(hold_errs[k][bname]['vz'])) if hold_errs[k][bname]['vz'] else None,
                model_angle_mae=float(np.mean(all_errs[k][bname]['angle'])) if all_errs[k][bname]['angle'] else None,
                hold_angle_mae=float(np.mean(hold_errs[k][bname]['angle'])) if hold_errs[k][bname]['angle'] else None,
            ) for bname in buckets}

    # touchdown ±100 ms held-out windows count (8-step windows overlapping touchdown ±100ms = ±5 control steps)
    w_td = val_rb.sample_windows(batch=1, horizon=8, rng=rng) if False else None
    td_win_starts = 0
    for eid in val_rb.order:
        ep = val_rb.episodes[eid]
        ts = ep.get('touch_step')
        if ts is not None:
            for t in range(max(0, ts - 5), min(ep['L'] - 8 + 1, ts + 6)):
                td_win_starts += 1
    report['touchdown_pm100ms_holdout_window_starts'] = int(td_win_starts)

    # First contact time MAE over 32-step open-loop rollout from starts near liftoff (touch expected within 32 steps)
    td_pairs = []
    n_with_pred_td = 0
    n_total_td_eval = 0
    for eid in val_rb.order:
        ep = val_rb.episodes[eid]
        ls, ts = ep.get('liftoff_step'), ep.get('touch_step')
        if ls is None or ts is None:
            continue
        local_idx = val_rb.order.index(eid) if False else None
        # find true_td_sub via eid position in order
        pos_in_order = val_rb.order.index(eid) if False else None
    # map eid -> true_td_sub stored in list matching add order (eid == index since fresh val_rb)
    for eid in val_rb.order:
        ep = val_rb.episodes[eid]
        td_sub_true = true_td_sub[eid]
        ls = ep.get('liftoff_step')
        if td_sub_true is None or ls is None:
            continue
        # choose start t so first contact occurs within 32 steps
        t = max(0, (td_sub_true // 10) - 14)
        if t + 32 > ep['L'] or (td_sub_true - t * 10) > 32 * 10 - 5:
            continue
        n_total_td_eval += 1
        s_cur = torch.from_numpy(ep['s'][t][None]).float().to(device)
        u_seq = torch.from_numpy(ep['u_wm'][t:t + 32][None]).float().to(device)
        ctx = torch.tensor([[(ep['mu'] - 1.0) * 10.0]], dtype=torch.float32, device=device)
        pred_td_sub = None
        was_air = False
        with torch.no_grad():
            for j in range(32):
                s_cur, _, aux = wm.step(s_cur, u_seq[:, j], ctx)
                sl = aux['sub_loads'][0].cpu().numpy() * 1000.0  # (10,2)
                for s_sub in range(10):
                    if sl[s_sub, 0] < 5.0 and sl[s_sub, 1] < 5.0:
                        was_air = True
                    elif was_air and sl[s_sub, 0] >= 5.0:
                        # first touch: any wheel >=5N after predicted airborne substeps
                        pred_td_sub = j * 10 + s_sub
                        break
                    if pred_td_sub is not None:
                        break
                if pred_td_sub is not None:
                    break
        if pred_td_sub is not None:
            n_with_pred_td += 1
            td_pairs.append(abs(pred_td_sub - td_sub_true) * 0.002 * 1000.0)
    report['first_touchdown_time'] = dict(
        n_eval=n_total_td_eval, n_predicted_within_32steps=n_with_pred_td,
        mae_ms=float(np.mean(td_pairs)) if td_pairs else None,
        p50_ms=float(np.median(td_pairs)) if td_pairs else None,
        p90_ms=float(np.percentile(td_pairs, 90)) if td_pairs else None,
        hold_baseline_touch_mae_ms=None,
        hold_baseline_note='保持预测无状态演化，起点在空中时永远预测不到落地（误差无界）',
    )
    # Gate: model beats hold on 8-step angle & vz (average across buckets where both exist) and touchdown MAE <= 20ms
    c8 = report['hold_comparison']['k8']
    mvz = np.mean([c8[b]['model_vz_mae'] for b in c8 if c8[b]['model_vz_mae'] is not None])
    hvz = np.mean([c8[b]['hold_vz_mae'] for b in c8 if c8[b]['hold_vz_mae'] is not None])
    mang = np.mean([c8[b]['model_angle_mae'] for b in c8 if c8[b]['model_angle_mae'] is not None])
    hang = np.mean([c8[b]['hold_angle_mae'] for b in c8 if c8[b]['hold_angle_mae'] is not None])
    td_mae = report['first_touchdown_time']['mae_ms']
    gate_pass = (mvz < hvz and mang < hang and td_mae is not None and td_mae <= 20.0
                 and report['touchdown_pm100ms_holdout_window_starts'] >= 128)
    report['gate'] = dict(
        k8_model_vz_mean=float(mvz), k8_hold_vz_mean=float(hvz),
        k8_model_angle_mean=float(mang), k8_hold_angle_mean=float(hang),
        td_mae_ms=td_mae, td_mae_threshold_ms=20.0,
        holdout_touch_window_starts=report['touchdown_pm100ms_holdout_window_starts'],
        passed=bool(gate_pass),
    )
    wm.to('cpu')
    return report
