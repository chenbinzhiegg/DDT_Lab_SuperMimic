"""J94 在线训练循环：J94-full（SuperMimic 可微世界模型 + BPTT + λ-return critic）与 R4（等采样 BC 无模型对照）。"""
import json
import math
import os
import time
from pathlib import Path
import multiprocessing as mp

import numpy as np
import torch
from torch.nn import functional as F

from methods.j94.config import build_config
from methods.j94.observation import compute_action_bounds, NOISE_HW_NP, SCALE_NP
from methods.j94.policy import J94Policy, export_task_inference, init_cstate, step_cstate, cstate_from_episode_prefix
from methods.j94.world_model import WorldModel, wm_window_loss, compute_gae_lambda_targets, analytic_obs_from_state
from methods.j94.reward import init_reward_stage, step_reward
from methods.j94.replay import ReplayBuffer
from methods.j94.sim import build_fixed_model, InputManifest, run_j94_episode
from methods.j94.pretrain import BCPool
from methods.j94.state import S_DIM

GO_CHOICES_MS = (400.0, 460.0, 520.0, 580.0, 640.0)

# ---------------------------------------------------------------------------
# Worker-side CPU collection (no CUDA touched inside fork workers)
# ---------------------------------------------------------------------------
_W_MODEL = None
_W_POL = None
_W_AC = None
_W_AH = None


def _pool_init():
    global _W_MODEL, _W_POL, _W_AC, _W_AH
    torch.set_num_threads(1)
    _W_MODEL = build_fixed_model()
    _W_POL = J94Policy().eval()
    for p in _W_POL.parameters():
        p.requires_grad_(False)
    _W_AC, _W_AH, _, _ = compute_action_bounds(_W_MODEL)


def _worker_collect(spec):
    sd = spec['policy_sd']
    _W_POL.load_state_dict(sd, strict=False)
    _W_POL.eval()
    gms = spec['go_ms']
    mf = InputManifest('online', spec['seed'], 1, condition='train_noisy_all',
                       nominal_go_ms=(520.0 if np.isnan(gms) else float(gms)),
                       target_deg=spec['target_deg'], speed_mps=spec['speed_mps'])
    mf.mu[0] = float(spec['mu'])
    mf.noise_on[0] = bool(spec['noise_on'])
    mf.go_ms[0] = gms  # NaN => no external request and no_go_mode=1
    gen = torch.Generator().manual_seed(int(spec['seed']) * 7 + 13)
    t0 = time.time()
    out = run_j94_episode(
        _W_MODEL, _W_POL, _W_AC, _W_AH, mf, 0,
        target_deg=spec['target_deg'], speed_mps=spec['speed_mps'],
        fixed_intent=bool(spec['fixed_intent']), compute_reward=True,
        terminate_on_fall=True, exploration_std=spec.get("exploration_std", 0.1), generator=gen,
        ref_b_seq=spec.get('ref_b_seq'), interface_tag=spec['interface'], interface_mode=spec['interface'],
        start_override=spec.get('start_override'),
    )
    ep = out['episode']
    ep['liftoff_step'] = ep.get('liftoff_step')
    ep['touch_step'] = ep.get('touch_step')
    # keep episode self-contained and slim for replay (no giant pose history needed inside replay)
    ep.pop('ref_b', None) if spec['interface'] != 'ref' else None
    if 'ref_b' in ep and ep['ref_b'].shape[0] != ep['s'].shape[0]:
        idx = np.minimum(np.arange(ep['s'].shape[0]), ep['ref_b'].shape[0] - 1)
        ep['ref_b'] = ep['ref_b'][idx]
    summary = dict(steps=ep['s'].shape[0] - 1, reward=float(ep['reward'].sum()),
                   done=bool(ep['done'].sum() > 0), strict_pass=bool(out['strict']['passed']),
                   j92_pass=bool(out['j92'].get('passed', False)),
                   landed=bool(out['strict']['landing']),
                   mu=float(spec['mu']), noise_on=bool(spec['noise_on']),
                   interface=spec['interface'], target_deg=spec['target_deg'],
                   wall_s=time.time() - t0)
    # strip bulky trace/qpos storage after snapshot keys already in ep (keep qpos_b/qvel_b for snapshot resets)
    ep['trace_summary'] = np.asarray([out['strict'].get('air_deg', np.nan), out['strict'].get('peak_N', np.nan)], dtype=np.float32)
    return ep, summary


# ---------------------------------------------------------------------------
# Curriculum and interface sampling
# ---------------------------------------------------------------------------

def interface_prob_ref(u):
    # u is 1-based global update number
    if u <= 1000:
        return 0.5
    if u <= 2000:
        return 0.25
    return 0.0


def sample_episode_plan(u, interface, rng):
    """Return per-episode task/intent settings per §3.3 curriculum and §7 fixed-intent branch."""
    # returns list of 4 dicts (target_deg, speed_mps, go_ms (float or nan), fixed_intent)
    plans = []
    for k in range(4):
        if u <= 100:
            # initial WM learning exploration mixture
            r = rng.random()
            if r < 0.25:
                plans.append(dict(target_deg=0.0, speed_mps=0.5, go_ms=float('nan'), fixed_intent=False))
            elif r < 0.5:
                deg = 0.0
                plans.append(dict(target_deg=deg, speed_mps=(0.0 if rng.random() < 0.5 else 0.5), go_ms=float(rng.choice(GO_CHOICES_MS)), fixed_intent=False))
            else:
                plans.append(dict(target_deg=90.0, speed_mps=0.5, go_ms=float(rng.choice(GO_CHOICES_MS)), fixed_intent=False))
            continue
        if u <= 600:
            # half in-place straight jump, half forward straight jump
            if rng.random() < 0.5:
                tdeg, spd = 0.0, 0.0   # in-place straight (A3 domain)
            else:
                tdeg, spd = 0.0, 0.5   # forward straight (B domain)
        elif u <= 1200:
            if interface == 'ref':
                # 45° is trained on task interface only
                tdeg = float(rng.choice([0.0, 90.0]))
            else:
                tdeg = float(rng.choice([0.0, 45.0, 90.0]))
            if abs(tdeg) < 1e-6:
                spd = 0.0 if rng.random() < 0.5 else 0.5
            else:
                spd = 0.5
        else:
            tdeg, spd = 90.0, 0.5

        if interface == 'ref':
            gms, fi = 520.0, False
        else:
            fi = False
            if rng.random() < 0.10:
                gms = float('nan')
            elif u > 1200 and rng.random() < 0.20:
                fi, gms = True, 0.0
            else:
                gms = float(rng.choice(GO_CHOICES_MS))
        plans.append(dict(target_deg=tdeg, speed_mps=spd, go_ms=gms, fixed_intent=fi))
    return plans


# ---------------------------------------------------------------------------
# D.1 return-based bin sampling (50% uniform, 40% softmax(-25 G_b / G_max), 10% history)
# ---------------------------------------------------------------------------

class ReturnBinTracker:
    def __init__(self):
        self.bin_sum = np.zeros(3)
        self.bin_cnt = np.zeros(3)
        self.soft_hist = []

    def add_episode_reward(self, rewards):
        # rewards np array (L,)
        L = len(rewards)
        for b in range(3):
            lo, hi = b * 50, min((b + 1) * 50, L)
            if hi > lo:
                self.bin_sum[b] += float(np.sum(rewards[lo:hi]))
                self.bin_cnt[b] += 1.0

    def weights(self):
        mean_b = np.where(self.bin_cnt > 0, self.bin_sum / np.maximum(self.bin_cnt, 1.0), 0.0)
        gmax = max(float(np.max(np.abs(mean_b))), 1e-3)
        logits = -25.0 * mean_b / gmax
        logits = logits - np.max(logits)
        e = np.exp(logits)
        w_soft = e / np.sum(e)
        self.soft_hist.append(w_soft)
        self.soft_hist = self.soft_hist[-50:]
        hist_mean = np.mean(self.soft_hist, axis=0) if self.soft_hist else np.ones(3) / 3.0
        w = 0.5 * np.ones(3) / 3.0 + 0.4 * w_soft + 0.1 * hist_mean
        return w / w.sum()


# ---------------------------------------------------------------------------
# Reference bank for full-reference interface and ref imagination
# ---------------------------------------------------------------------------

class RefBank:
    def __init__(self, fix_dir, split_json):
        split = json.loads(Path(split_json).read_text())
        bank90, bank0_inplace, bank0_fwd = [], [], []
        for src in ('D43', 'Dfixed', 'C43', 'A3', 'B'):
            eps = np.load(str(Path(fix_dir) / f'{src}.npz'), allow_pickle=True)['eps'].tolist()
            tr = set(split['train_indices'][src])
            for e in eps:
                if e['index'] in tr and e['positive']:
                    rb = e['ref_b'].astype(np.float32)
                    if rb.shape[0] < 151:
                        rb = np.vstack([rb, np.repeat(rb[-1:], 151 - rb.shape[0], axis=0)])
                    rb = rb[:151]
                    if src in ('D43', 'Dfixed', 'C43'):
                        bank90.append(rb)
                    elif src == 'A3':
                        bank0_inplace.append(rb)
                    else:
                        bank0_fwd.append(rb)
        self.arr = np.stack(bank90 + bank0_inplace + bank0_fwd).astype(np.float32)
        self.idx90 = np.arange(0, len(bank90))
        self.idx_a3 = np.arange(len(bank90), len(bank90) + len(bank0_inplace))
        self.idx_b = np.arange(len(bank90) + len(bank0_inplace), len(bank90) + len(bank0_inplace) + len(bank0_fwd))
        self.torch_all = None

    def pick_for_target(self, target_deg, speed_mps, rng):
        tdeg, spd = float(target_deg), float(speed_mps)
        if abs(tdeg) >= 45.0:
            pool = self.idx90
        elif abs(spd) < 0.1:
            pool = self.idx_a3
        else:
            pool = self.idx_b
        i = int(pool[int(rng.integers(0, len(pool)))])
        return self.arr[i], i

    def to_torch(self, device):
        if self.torch_all is None:
            self.torch_all = torch.from_numpy(self.arr).to(device)
        return self.torch_all


# ---------------------------------------------------------------------------
# Full-R4 supervised BC update on 128 demo segments (no WM/BPTT)
# ---------------------------------------------------------------------------

def bc_update_segment(pol, bc_pool, opt, target_deg, speed_mps, interface, device, batch=128, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    tdeg, spd = float(target_deg), float(speed_mps)
    if abs(tdeg) >= 60.0:
        key = 'jump90'
    elif abs(spd) < 0.1:
        key = 'A3'
    elif abs(tdeg) < 1.0:
        key = 'B'
    else:
        # 45° has no offline demo (never linearly scaled from 90°): R4 draws from existing straight/90 pools only
        key = 'jump90' if rng.random() < 0.5 else 'B'
    pool = bc_pool.pools[key]
    hw = np.zeros((batch, 10, 31), dtype=np.float32)
    intent = np.zeros((batch, 4), dtype=np.float32)
    rfut = np.zeros((batch, 10, 18), dtype=np.float32)
    ut = np.zeros((batch, 8), dtype=np.float32)
    wt = np.zeros((batch, 8), dtype=np.float32)
    for i in range(batch):
        it = pool[int(rng.integers(0, len(pool)))]
        L = it['L']
        # align segment with current target/speed conditions (intent given to task encoder reflects sampled task condition)
        t = int(rng.integers(0, L))
        hw[i] = it['hist_w_all'][t]
        intent[i] = it['intent'][t]
        rfut[i] = it['ref_fut_all'][t]
        ut[i] = it['u_bc'][t]
        wt[i] = it['sat_w'][t]

    hw_t = torch.from_numpy(hw).to(device)
    in_t = torch.from_numpy(intent).to(device)
    rf_t = torch.from_numpy(rfut).to(device)
    ut_t = torch.from_numpy(ut).to(device)
    wt_t = torch.from_numpy(wt).to(device)
    with torch.no_grad():
        h = torch.zeros(batch, 64, device=device)
        for j in range(9):
            h = pol.decoder.gru(hw_t[:, j, :], h)
    pol.train()
    if interface == 'ref':
        for p in pol.ref_encoder.parameters(): p.requires_grad_(True)
        for p in pol.task_encoder.parameters(): p.requires_grad_(False)
        z = pol.ref_encoder(rf_t)
    else:
        for p in pol.task_encoder.parameters(): p.requires_grad_(True)
        for p in pol.ref_encoder.parameters(): p.requires_grad_(False)
        z = pol.task_encoder(in_t, hw_t)
    uh, _ = pol.decoder(z, hw_t, h)
    loss = (wt_t * (uh - ut_t).square()).sum() / wt_t.sum()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(pol.ref_encoder.parameters() if interface == 'ref' else pol.task_encoder.parameters(), 1.0, error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(pol.decoder.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    for p in pol.parameters():
        p.requires_grad_(True)
    return float(loss.detach())


# ---------------------------------------------------------------------------
# J94-full WM update and imagination actor/critic update (paper Eq 2 & Eq 3)
# ---------------------------------------------------------------------------

def wm_online_step(wm, opt_wm, rb, device, batch=384, horizon=8, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    w = rb.sample_windows(batch=batch, horizon=horizon, rng=rng)
    wm.train()
    for p in wm.parameters():
        p.requires_grad_(True)
    loss, info, _ = wm_window_loss(
        wm, torch.from_numpy(w['s0']).to(device), torch.from_numpy(w['u_seq']).to(device),
        torch.from_numpy(w['ctx']).to(device), torch.from_numpy(w['target_s_seq']).to(device),
        torch.from_numpy(w['done_seq']).to(device), torch.from_numpy(w['loads_N_seq']).to(device),
        torch.from_numpy(w['supp_frac_seq']).to(device), torch.from_numpy(w['peak_N_seq']).to(device))
    opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0, error_if_nonfinite=True)
    opt_wm.step()
    info = dict(info)
    info['wm_grad_norm'] = float(gnorm)
    info['bucket_counts'] = w['bucket_counts']
    info['bucket_shortfalls'] = w['shortfalls']
    return info


def full_actor_critic_step(pol, wm, rb, ref_bank, interface, device, opt_actor_task, opt_actor_ref,
                           opt_critic_task, opt_critic_ref, gamma=0.99, lam=0.95, H=32, B=128, rng=None):
    """One imagination-based actor and critic update on interface ('task' or 'ref')."""
    rng = np.random.default_rng() if rng is None else rng
    st = rb.sample_imag_starts(batch=B, rng=rng)
    s0 = torch.from_numpy(st['s0']).to(device)
    ctx = torch.from_numpy(st['ctx']).to(device)
    # prefix rebuild with current weights (no cross-reset, hidden state reconstructed from prefix)
    pol.eval()
    cs_cur = cstate_from_episode_prefix(
        pol, st['obs_ep'], st['ctrl_ep'], st['go_ep'], st['t0'],
        target_rad=st['target_rad'], speed_mps=st['speed'],
        fixed_intent=False, device=device)
    # restore per-episode fixed_intent latch where needed
    fi_mask = torch.tensor(st['fixed_intent'], device=device, dtype=torch.bool)
    if fi_mask.any():
        cs_cur['go'] = torch.where(fi_mask, torch.ones_like(cs_cur['go']), cs_cur['go'])
        cs_cur['fixed_intent'] = False  # keep tensor go latch explicitly

    # reference bank for ref imagination
    ref_bank_t = ref_bank.to_torch(device) if interface == 'ref' else None
    ref_sel_idx = []
    if interface == 'ref':
        for b in range(B):
            tdeg = math.degrees(st['target_rad'][b])
            spd = st['speed'][b]
            if abs(tdeg) >= 45.0:
                ref_sel_idx.append(int(ref_bank.idx90[int(rng.integers(0, len(ref_bank.idx90)))]))
            elif abs(spd) < 0.1:
                ref_sel_idx.append(int(ref_bank.idx_a3[int(rng.integers(0, len(ref_bank.idx_a3)))]))
            else:
                ref_sel_idx.append(int(ref_bank.idx_b[int(rng.integers(0, len(ref_bank.idx_b)))]))
        ref_sel_idx = torch.tensor(ref_sel_idx, device=device, dtype=torch.long)

    t0_arr = torch.tensor(st['t0'], device=device, dtype=torch.long)
    target_rad_t = torch.tensor(st['target_rad'], device=device, dtype=torch.float32)
    speed_t = torch.tensor(st['speed'], device=device, dtype=torch.float32)
    no_go_t = torch.tensor(st['no_go_mode'], device=device, dtype=torch.float32)
    # external go schedule (step index where external request begins; -1 for no request)
    go_step_arr = np.array([int((rb.episodes[int(eid)].get('go_ms_nominal', 520.0) / 20.0)) if not np.isnan(rb.episodes[int(eid)].get('go_ms_nominal', 520.0)) else -1
                           for eid in st['ep_ids']], dtype=np.int64)
    go_step_t = torch.tensor(go_step_arr, device=device, dtype=torch.long)
    noise_active_t = torch.tensor([(1.0 if (b % 2 == 0) else 0.0) for b in range(B)], device=device, dtype=torch.float32)[:, None]
    g_noise = torch.Generator(device=device).manual_seed(int(rng.integers(0, 2**31 - 1)))

    center_t = wm.get_buffer('action_center') if hasattr(wm, 'get_buffer') and 'action_center' in dict(wm.named_buffers()) else None
    ac_t = torch.tensor(_ACTION_CENTER, device=device, dtype=torch.float32)
    ah_t = torch.tensor(_ACTION_HALF, device=device, dtype=torch.float32)

    # Freeze WM weights and critic weights for actor backward (actor params keep gradients through WM)
    # Clear stale .grad buffers on all modules so gradient-flow audit reflects ONLY this actor backward.
    for p in wm.parameters():
        p.grad = None
        p.requires_grad_(False)
    for p in pol.parameters():
        p.grad = None
    critic = pol.critic_task if interface == 'task' else pol.critic_ref
    for p in critic.parameters():
        p.requires_grad_(False)

    rstage = init_reward_stage(B, device, dtype=torch.float32)
    r_list, d_list, s_before_list, intent_before_list, v_after_list = [], [], [], [], []
    # survival weight c_0 = 1, c_{t+1} = c_t (1 - d_{t+1}); value at terminal boundary uses critic on s_H
    s_cur = s0
    J_sum = torch.zeros(B, device=device)
    with torch.enable_grad():
        for h in range(H):
            obs_base = analytic_obs_from_state(s_cur, speed_t)
            obs_noisy = obs_base + noise_scaled_torch_like(obs_base, noise_active_t, g_noise)
            go_ext_h = ((go_step_t >= 0) & (t0_arr + h >= go_step_t)).to(torch.float32)
            rf_step = None
            if interface == 'ref':
                # future 10 frames of reference for imagined step h at trajectory index (t0 + h + 1 + k)
                base_rb = ref_bank_t[ref_sel_idx]  # (B, 151, 18)
                k_idx = torch.arange(10, device=device)[None, :]  # 1..10
                idx = (t0_arr[:, None] + h + 1 + k_idx).clamp(max=150)  # (B,10)
                rf_step = torch.gather(base_rb, 1, idx[:, :, None].expand(-1, -1, 18))
            u_raw, u_exec, ctrl_sent, u_sent, cs_next, intent_h = step_cstate(
                pol, cs_cur, obs_noisy, go_ext_h, ac_t, ah_t, delay_steps=0,
                exploration_std=0.0, interface=interface, ref_future=rf_step)
            s_next, term_logit, aux = wm.step(s_cur, u_sent, ctx)
            d_prob = torch.sigmoid(term_logit)
            # time truncation label: reaching episode end is truncation (timeout reward handled by timeout_now)
            timeout_now = ((t0_arr + h + 1) >= 150).to(torch.float32)
            ref_next = rf_step[:, 0, :] if (interface == 'ref' and rf_step is not None) else None
            r_h, rstage, _, _ = step_reward(
                s_cur, s_next, u_exec, aux['sub_loads'], torch.sigmoid(aux['bearing_logits']), torch.sigmoid(term_logit), target_rad_t, speed_t,
                cs_next['go'], rstage, hard=False, no_go_mode=no_go_t, timeout_now=timeout_now,
                interface=interface, ref_next=ref_next)

            if h == 0:
                surv_before = torch.ones(B, device=device)
            J_sum = J_sum + (gamma ** h) * surv_before * r_h
            surv_before = surv_before * (1.0 - d_prob)

            s_before_list.append(s_cur)
            intent_before_list.append(intent_h)
            r_list.append(r_h)
            d_list.append(d_prob)
            # value of next state V(s_{h+1}) with intent at next step (computed with critic; no grad needed for targets)
            if h < H - 1:
                with torch.no_grad():
                    # compute next-step intent estimate from cs_next's state for V(s_{h+1})
                    in_next = torch.stack([cs_next['speed'], torch.sin(cs_next['target_rad'] - cs_next['yaw_est']),
                                           torch.cos(cs_next['target_rad'] - cs_next['yaw_est']), cs_next['go']], dim=-1)
                    v_next_det = critic(s_next, in_next, ctx)
                v_after_list.append(v_next_det)
            else:
                in_H = torch.stack([cs_next['speed'], torch.sin(cs_next['target_rad'] - cs_next['yaw_est']),
                                    torch.cos(cs_next['target_rad'] - cs_next['yaw_est']), cs_next['go']], dim=-1)
                v_H = critic(s_next, in_H, ctx)
                v_after_list.append(v_H.detach())
            s_cur, cs_cur = s_next, cs_next

    c_H = surv_before
    # Eq 2: J(θ) = E[ Σ γ^t ĉ_t r̂_{t+1} + γ^H ĉ_H V(ŝ_H, g, ξ) ]
    J = (J_sum + (gamma ** H) * c_H * v_H).mean()

    actor_params = pol.actor_task_params() if interface == 'task' else pol.actor_ref_params()
    opt_actor = opt_actor_task if interface == 'task' else opt_actor_ref
    opt_actor.zero_grad(set_to_none=True)
    loss_actor = -J
    if not torch.isfinite(loss_actor):
        raise FloatingPointError('nonfinite imagination loss')
    loss_actor.backward()
    # global grad norm clip 1 then per-element clip 0.1 (paper A.4 / design 3.2)
    a_gnorm = torch.nn.utils.clip_grad_norm_(actor_params, 1.0, error_if_nonfinite=True)
    for p in actor_params:
        if p.grad is not None:
            p.grad.data.clamp_(-0.1, 0.1)
    opt_actor.step()
    wm_grad_max = 0.0
    for p in wm.parameters():
        if p.grad is not None:
            wm_grad_max = max(wm_grad_max, float(p.grad.abs().max()))

    # Eq 3 λ-return targets (computed once with detached value sequence V(s_1)..V(s_H) and rewards/detached termination)
    # Note: last element v_after_list[H-1] is V(s_H); compute_gae_lambda_targets expects columns V(s_1)..V(s_H)
    # and uses v_seq[:, t] as V_{t+1} for t<H-1, i.e. needs V(s_{t+1}) at column t!
    # Build v_seq_for_eq3 where column t is V(s_{t+1}): that IS v_after_list[t] (= V(s_{t+1}))!
    v_seq_eq3 = torch.stack(v_after_list, dim=1).detach()  # col t = V(s_{t+1}) for t=0..H-1 (col H-1 = V(s_H))
    # compute_gae_lambda_targets internally uses v_seq[:, t] for V_{t+1}? Check unit test convention:
    # In unit test v_seq columns were V(s1), V(s2), V(s3) and formula used v_seq[:, t] as V_{t+1} for t<H-1 (which is V(s_{t+1})). Correct!
    r_ten = torch.stack(r_list, dim=1).detach()
    d_ten = torch.stack(d_list, dim=1).detach()
    targets = compute_gae_lambda_targets(r_ten, d_ten, v_seq_eq3)  # (B, H), detached (gamma=0.99, lam=0.95)
    # verify function supports gamma/lam args below
    for p in critic.parameters():
        p.requires_grad_(True)
    pol.train()
    s_flat = torch.stack(s_before_list, dim=1).detach().reshape(-1, s0.shape[1])
    in_flat = torch.stack(intent_before_list, dim=1).detach().reshape(-1, 4)
    ctx_flat = ctx.unsqueeze(1).expand(-1, H, -1).reshape(-1, 1)
    tgt_flat = targets.reshape(-1)
    if not torch.isfinite(tgt_flat).all():
        raise FloatingPointError('nonfinite critic targets')
    opt_critic = opt_critic_task if interface == 'task' else opt_critic_ref
    N = s_flat.shape[0]
    critic_loss_last = 0.0
    for _ep in range(5):
        perm = torch.randperm(N, device=device)
        for chunk in perm.chunk(4):
            v_pred = critic(s_flat[chunk], in_flat[chunk], ctx_flat[chunk])
            l_v = F.mse_loss(v_pred, tgt_flat[chunk])
            opt_critic.zero_grad(set_to_none=True)
            l_v.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
            opt_critic.step()
            critic_loss_last = float(l_v.detach())

    for p in wm.parameters():
        p.requires_grad_(True)
    # gradient flow diagnostics (audit per interface update)
    ref_g = sum(float(p.grad.abs().sum()) for p in pol.ref_encoder.parameters() if p.grad is not None)
    task_g = sum(float(p.grad.abs().sum()) for p in pol.task_encoder.parameters() if p.grad is not None)
    dec_g = sum(float(p.grad.abs().sum()) for p in pol.decoder.parameters() if p.grad is not None)
    return dict(J_actor=float(J.detach()), loss_actor=float(loss_actor.detach()),
                actor_grad_norm=float(a_gnorm), wm_grad_max=wm_grad_max, critic_loss=critic_loss_last,
                grad_sum_task_enc=task_g, grad_sum_ref_enc=ref_g, grad_sum_decoder=dec_g,
                mean_reward_imag=float(r_ten.mean()), survival_end=float(c_H.mean().item()))


def noise_scaled_torch_like(obs_base, active_mask, generator):
    hw = torch.tensor(NOISE_HW_NP, device=obs_base.device, dtype=obs_base.dtype)
    sc = torch.tensor(SCALE_NP, device=obs_base.device, dtype=obs_base.dtype)
    u = torch.rand(obs_base.shape, device=obs_base.device, dtype=obs_base.dtype, generator=generator) * 2.0 - 1.0
    return u * hw * sc * active_mask


_ACTION_CENTER = None
_ACTION_HALF = None


# ---------------------------------------------------------------------------
# Main training driver
# ---------------------------------------------------------------------------

def run_training(arm='full', seed=42, updates=3000, device='cuda', workers=4, out_root='experiments/J94-v2b',
                 save_interval=250, initial_wm_only=100, smoke=False,
                 bc_prewarm_dir='experiments/J94-v1/prewarm', wm_prewarm_dir='experiments/J94-v1/prewarm_eventfix',
                 dataset_dir='experiments/J94-v1/dataset_eventfix'):
    global _ACTION_CENTER, _ACTION_HALF
    torch.manual_seed(seed)
    arm_dir_name = 'J94-full' if arm == 'full' else 'R4'
    out_dir = Path(out_root) / arm_dir_name / str(seed) / 'run1'
    if any((out_dir / f).exists() for f in ('train_summary.json', 'metrics.jsonl', 'config_snapshot.json', 'candidates')):
        raise RuntimeError(f'refusing to overwrite completed training results: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'candidates').mkdir(exist_ok=True)

    cfg = build_config()
    cfg.update(version='J94-v2', exploration_std=0.005, actor_lr=2e-6,
               penalty_limit=16, rollout='autoregressive')
    import hashlib
    cfg['base_sha256'] = cfg.pop('config_sha256', None)
    cfg['config_sha256'] = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
    (out_dir / 'config_snapshot.json').write_text(json.dumps(cfg, indent=2, default=str))

    # Fork pool created BEFORE moving training networks to CUDA (children CPU-only)
    ctx = mp.get_context('fork')
    pool = ctx.Pool(workers, initializer=_pool_init)

    m_ref = build_fixed_model()
    ac_np, ah_np, _, _ = compute_action_bounds(m_ref)
    _ACTION_CENTER = ac_np.copy()
    _ACTION_HALF = ah_np.copy()

    # Load shared pretrained snapshots (identical across full and R4 per seed)
    bc_ckpt = torch.load(f'{bc_prewarm_dir}/bc_seed{seed}.pt', map_location='cpu', weights_only=False)
    wm_ckpt = torch.load(f'{wm_prewarm_dir}/wm_pretrained.pt', map_location='cpu', weights_only=False)

    pol = J94Policy()
    pol.load_state_dict(bc_ckpt['policy_sd'])
    # save BC (R3) snapshot per run dir once for audit reference (shared prewarm dir already holds canonical)
    wm = WorldModel(wm_ckpt['mean'], wm_ckpt['std'])
    wm.load_state_dict(wm_ckpt['state_dict'])

    pol.to(device)
    wm.to(device)
    pol.eval()

    lr = 2e-4
    opt_wm = torch.optim.Adam(wm.parameters(), lr=lr)
    opt_actor_task = torch.optim.Adam(pol.actor_task_params(), lr=cfg["actor_lr"], betas=(0.9, 0.95))
    opt_actor_ref = torch.optim.Adam(pol.actor_ref_params(), lr=cfg["actor_lr"], betas=(0.9, 0.95))
    opt_critic_task = torch.optim.Adam(pol.critic_task.parameters(), lr=lr)
    opt_critic_ref = torch.optim.Adam(pol.critic_ref.parameters(), lr=lr)
    bc_opt = torch.optim.Adam(list(pol.task_encoder.parameters()) + list(pol.ref_encoder.parameters())
                              + list(pol.decoder.parameters()), lr=lr, betas=(0.9, 0.95))

    bc_pool = BCPool(f'{dataset_dir}/fixed', f'{dataset_dir}/split.json')
    ref_bank = RefBank(f'{dataset_dir}/fixed', f'{dataset_dir}/split.json')

    rb = ReplayBuffer(capacity=120000)
    tracker = ReturnBinTracker()
    rng = np.random.default_rng(seed + 99000)

    counters = dict(online_episodes=0, real_reset_episodes=0, snapshot_reset_episodes=0, prefix_replay_frames=0,
                    early_termination_episodes=0, total_control_steps=0, wm_imag_steps=0,
                    interface_counts=dict(task=0, ref=0), target_counts=dict(), snapshot_from_episode_steps=0)
    t_start = time.time()
    metrics_path = out_dir / 'metrics.jsonl'
    metrics_path.touch(exist_ok=False)

    grad_audit_once = {}
    for u in range(1, updates + 1):
        interface = 'ref' if rng.random() < interface_prob_ref(u) else 'task'
        counters['interface_counts'][interface] += 1
        if u <= initial_wm_only:
            # WM-only phase collects task-policy exploration episodes for broad dynamics
            collect_interface = 'task' if arm == 'full' else 'task'
        else:
            collect_interface = interface if arm == 'full' else 'task'

        plans = sample_episode_plan(u, collect_interface, rng)
        # For full ref collection episodes force ref interface on policy
        specs = []
        for k in range(4):
            p = plans[k]
            use_interface = interface if (arm == 'full' and u > initial_wm_only) else 'task'
            tdeg, spd = p['target_deg'], p['speed_mps']
            if arm == 'R4':
                # R4 collects with current task policy for identical interaction budget
                use_interface = 'task'
            # R4/ full fixed_intent applies to task interface only; ref keeps go=520
            if use_interface != 'task':
                p['go_ms'], p['fixed_intent'] = 520.0, False

            mu = float(rng.uniform(0.9, 1.1))
            noise_on = bool(rng.random() < 0.5)
            ref_b_seq, _ = ref_bank.pick_for_target(tdeg, spd, rng)
            start_override = None
            reset_kind = 'real_reset'
            # At least half from real reset; for 2 remaining slots use D.1 return-binned snapshot when replay has data
            if k >= 2 and len(rb.order) > 0 and u > 20 and rng.random() < 0.85:
                w_bin = tracker.weights()
                b_bin = int(rng.choice(3, p=w_bin))
                # pick a recent episode covering bin b
                cand_ids = list(rb.order[-min(len(rb.order), 240):])
                cand_valid = [eid for eid in cand_ids if rb.episodes[eid]['L'] > b_bin * 50 + 12]
                if cand_valid:
                    eid_src = cand_valid[int(rng.integers(0, len(cand_valid)))]
                    ep_src = rb.episodes[eid_src]
                    lo_t = b_bin * 50
                    hi_t = min((b_bin + 1) * 50 - 1, ep_src['L'] - 6)
                    t0_snap = int(rng.integers(lo_t, hi_t + 1)) if hi_t >= lo_t else 0
                    if t0_snap > 0:
                        with torch.no_grad():
                            cs_p = cstate_from_episode_prefix(
                                pol, [ep_src['obs_cur']], [ep_src['ctrl_sent']], [ep_src['go_latch']], [t0_snap],
                                target_rad=float(ep_src['target_rad']), speed_mps=float(ep_src['speed_mps']),
                                fixed_intent=bool(ep_src['fixed_intent']), device=device)
                            # rebuild hard reward event stage over prefix transitions 0..t0-1
                            rs_t = init_reward_stage(1, 'cpu', dtype=torch.float32)
                            for pr in range(t0_snap):
                                g_enter = torch.tensor([float(ep_src['go_latch'][pr])])
                                g_dur = torch.clamp(g_enter + (1.0 if (not np.isnan(ep_src['go_ms_nominal']) and pr * 20.0 >= ep_src['go_ms_nominal']) else 0.0), 0.0, 1.0)
                                _, rs_t, _, _ = step_reward(
                                    torch.from_numpy(ep_src['s'][pr])[None], torch.from_numpy(ep_src['s'][pr + 1])[None],
                                    torch.from_numpy(ep_src['u_exec'][pr])[None], torch.from_numpy(ep_src['loads_sub'][pr])[None] / 1000.0,
                                    None, None, torch.tensor([float(ep_src['target_rad'])]),
                                    torch.tensor([float(ep_src['speed_mps'])]), g_dur, rs_t, hard=True,
                                    no_go_mode=torch.tensor([float(ep_src.get('no_go_mode', 0.0))]),
                                    timeout_now=torch.tensor([1.0 if pr == 149 else 0.0]), interface='task')
                        cs_p_cpu = {k2: (v2.detach().cpu() if torch.is_tensor(v2) else v2) for k2, v2 in cs_p.items()}
                        start_override = dict(qpos=ep_src['qpos_b'][t0_snap], qvel=ep_src['qvel_b'][t0_snap],
                                              cs=cs_p_cpu, s_init=ep_src['s'][t0_snap], rstage=rs_t, t0=t0_snap)
                        reset_kind = 'snapshot_prefix_rebuild'
                        # Snapshot episode inherits source task context to avoid mismatched go/goal states mid-episode
                        tdeg = float(math.degrees(ep_src['target_rad']))
                        spd = float(ep_src['speed_mps'])
                        gms_snap = float(ep_src.get('go_ms_nominal', 520.0))
                        p['go_ms'] = gms_snap
                        p['fixed_intent'] = bool(ep_src['fixed_intent'])
                        counters['snapshot_reset_episodes'] += 1
                        counters['prefix_replay_frames'] += t0_snap
                    else:
                        counters['real_reset_episodes'] += 1
                else:
                    counters['real_reset_episodes'] += 1
            else:
                counters['real_reset_episodes'] += 1

            counters['target_counts'][str(int(round(tdeg)))] = counters['target_counts'].get(str(int(round(tdeg))), 0) + 1
            specs.append(dict(
                seed=int(seed * 100000 + u * 10 + k), policy_sd={k2: v.detach().cpu() for k2, v in pol.state_dict().items()
                                                               if not k2.startswith('critic')},
                target_deg=tdeg, speed_mps=spd, go_ms=p['go_ms'], fixed_intent=p['fixed_intent'],
                interface=use_interface, mu=mu, noise_on=noise_on, exploration_std=cfg['exploration_std'],
                ref_b_seq=(ref_b_seq if use_interface == 'ref' else None),
                start_override=start_override, reset_kind=reset_kind,
            ))

        t_col0 = time.time()
        collected = pool.map(_worker_collect, specs)
        t_col = time.time() - t_col0

        for ep, sm in collected:
            if not np.isfinite(ep['reward']).all() or not np.isfinite(ep['s']).all():
                raise FloatingPointError(f'bad rollout seed={seed} u={u}')
            rb.add_episode(ep)
            tracker.add_episode_reward(ep['reward'])
            counters['online_episodes'] += 1
            counters['total_control_steps'] += sm['steps']
            if sm['done']:
                counters['early_termination_episodes'] += 1

        # Parameter updates
        wm_info = None
        actor_info = None
        bc_loss_val = None
        t_upd0 = time.time()
        if arm == 'full':
            # World model updated every update (including first 100)
            wm_info = wm_online_step(wm, opt_wm, rb, device, batch=384, horizon=8, rng=rng)
            if u > initial_wm_only:
                # Interface curriculum sampling for parameter update
                if u <= 1000:
                    iface_upd = 'ref' if rng.random() < 0.5 else 'task'
                elif u <= 2000:
                    iface_upd = 'ref' if rng.random() < 0.25 else 'task'
                else:
                    iface_upd = 'task'
                actor_info = full_actor_critic_step(
                    pol, wm, rb, ref_bank, iface_upd, device, opt_actor_task, opt_actor_ref,
                    opt_critic_task, opt_critic_ref, gamma=0.99, lam=0.95, H=32, B=128, rng=rng)
                counters['wm_imag_steps'] += 128 * 32
                if u not in grad_audit_once and iface_upd not in grad_audit_once:
                    grad_audit_once[iface_upd] = {k2: actor_info[k2] for k2 in ('wm_grad_max', 'grad_sum_task_enc', 'grad_sum_ref_enc', 'grad_sum_decoder')}
        else:
            # R4: first 100 updates only collect; afterwards 128 demo windows one supervised update per collection
            if u > initial_wm_only:
                # use current curriculum target representative for this update's supervised batch
                tdeg_cur = 0.0 if u <= 600 else (90.0 if u > 1200 else float(rng.choice([0.0, 45.0, 90.0])))
                spd_cur = 0.0 if (u <= 600 and rng.random() < 0.5) else 0.5
                bc_loss_val = bc_update_segment(pol, bc_pool, bc_opt, tdeg_cur, spd_cur, 'task', device, batch=128, rng=rng)
        pol.eval()
        torch.cuda.empty_cache() if u % 50 == 0 else None

        rec = dict(u=u, arm=arm, seed=seed, interface_collected=collect_interface,
                   online_episodes=counters['online_episodes'], total_control_steps=counters['total_control_steps'],
                   early_terminations=counters['early_termination_episodes'],
                   snapshot_resets=counters['snapshot_reset_episodes'], prefix_replay_frames=counters['prefix_replay_frames'],
                   real_resets=counters['real_reset_episodes'],
                   batch_strict_pass=int(sum(sm['strict_pass'] for _, sm in collected)),
                   batch_j92_pass=int(sum(sm['j92_pass'] for _, sm in collected)),
                   batch_mean_reward=float(np.mean([sm['reward'] for _, sm in collected])),
                   batch_reward_parts={k2: float(np.mean([ep.get('reward_parts_sum', {}).get(k2, 0.0) for ep, _ in collected])) for k2 in ('always', 'wait', 'flight', 'touch', 'post', 'reflow', 'fall', 'ref')},
                   mean_steps=float(np.mean([sm['steps'] for _, sm in collected])),
                   wm_state_mse=(wm_info['state_mse'] if wm_info else None),
                   wm_load_sub_huber=(wm_info['sub_huber'] if wm_info else None),
                   wm_loss_info=(wm_info if wm_info is None else {k2: v for k2, v in wm_info.items() if isinstance(v, (int, float))}),
                   actor_info=actor_info, bc_loss=bc_loss_val, collect_s=t_col, update_s=time.time() - t_upd0,
                   total_elapsed_s=time.time() - t_start)
        with torch.no_grad():
            if not torch.stack([p.isfinite().all() for net in (pol, wm) for p in net.parameters()]).all():
                raise FloatingPointError(f'bad weights seed={seed} u={u}')
        with open(metrics_path, 'a') as f:
            f.write(json.dumps(rec, allow_nan=False) + '\n')
        if u % 25 == 0 or u == 1 or u == initial_wm_only + 1:
            print(f'[{arm} seed {seed}] u={u}/{updates} meanR={rec["batch_mean_reward"]:.2f} steps={rec["mean_steps"]:.0f} '
                  f'strict={rec["batch_strict_pass"]}/4 j92={rec["batch_j92_pass"]}/4 wm_mse={rec["wm_state_mse"]} '
                  f'col_s={t_col:.2f} upd_s={rec["update_s"]:.2f} tot_min={(time.time()-t_start)/60:.1f}', flush=True)

        if u % save_interval == 0 or u == updates:
            ck = dict(policy_sd={k2: v.detach().cpu() for k2, v in pol.state_dict().items()},
                      wm_state_dict={k2: v.detach().cpu() for k2, v in wm.state_dict().items()},
                      action_center=ac_np, action_half=ah_np, update=u, seed=seed, arm=arm,
                      config_sha256=cfg.get('config_sha256'), wm_mean=wm.state_mean.detach().cpu().numpy(),
                      wm_std=wm.state_std.detach().cpu().numpy())
            torch.save(ck, out_dir / 'candidates' / f'cand_{u:04d}.pt')
            if u == updates:
                inf_path = str(out_dir / f'final_inf_seed{seed}.pt')
                export_task_inference(pol, ac_np, ah_np, inf_path)

    pool.close()
    pool.join()
    summary = dict(arm=arm, seed=seed, updates=updates, out_dir=str(out_dir), counters=counters,
                   grad_audit_once=grad_audit_once, elapsed_s=time.time() - t_start,
                   device=device, workers=workers,
                   r4_supervision_note=('R4 uses no WM and no BPTT; first 100 updates collection only, afterwards 128 offline demo windows per update. Online interactions are collected for equal episode/control-step budget and are not used for supervision.'
                                        if arm == 'R4' else None))
    (out_dir / 'train_summary.json').write_text(json.dumps(summary, indent=2, default=str))
    return summary
