import numpy as np
import torch
import torch.nn as nn

from methods.j94.observation import (
    WHITELIST_IDX, WHITELIST_DIM, ACTION_DIM, HOME_Q, YawEstimator, build_frame_np, whitelist_np,
)

REF_DIM = 18
INTENT_DIM = 4
GRU_DIM = 64
S_DIM = 68
CRITIC_IN = S_DIM + INTENT_DIM + 1  # 73 privileged input dims for critics


def make_mlp(in_dim, hidden, out_dim, out_tanh=False, activation=nn.SiLU):
    layers = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), activation()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    if out_tanh:
        layers.append(nn.Tanh())
    net = nn.Sequential(*layers)
    return net


class RefEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = make_mlp(10 * REF_DIM, [256, 256], 32, out_tanh=True)

    def forward(self, ref_future):
        # ref_future: (B, 10, REF_DIM) or (B, 10*REF_DIM)
        return self.net(ref_future.flatten(1))


class TaskEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = make_mlp(INTENT_DIM + 10 * WHITELIST_DIM, [256, 256], 32, out_tanh=True)

    def forward(self, intent, hist_w):
        return self.net(torch.cat([intent, hist_w.flatten(1)], dim=-1))


class SharedDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRUCell(WHITELIST_DIM, GRU_DIM)
        self.mlp = make_mlp(32 + 10 * WHITELIST_DIM + GRU_DIM, [256, 256], ACTION_DIM, out_tanh=True)

    def forward(self, z, hist_w, h):
        h_new = self.gru(hist_w[:, -1, :], h)
        u = self.mlp(torch.cat([z, hist_w.flatten(1), h_new], dim=-1))
        return u, h_new


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = make_mlp(CRITIC_IN, [256, 256], 1)

    def forward(self, s, intent, ctx):
        return self.net(torch.cat([s, intent, ctx], dim=-1)).squeeze(-1)


class J94Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.task_encoder = TaskEncoder()
        self.ref_encoder = RefEncoder()
        self.decoder = SharedDecoder()
        self.critic_task = Critic()
        self.critic_ref = Critic()
        self.register_buffer('whitelist_idx', torch.tensor(WHITELIST_IDX, dtype=torch.long), persistent=False)
        self.register_buffer('standing_ctrl', torch.tensor(HOME_Q, dtype=torch.float32), persistent=False)

    def forward_task(self, intent, hist_w, h):
        z = self.task_encoder(intent, hist_w)
        u, h_new = self.decoder(z, hist_w, h)
        return u, h_new, z

    def forward_ref(self, ref_future, hist_w, h):
        z = self.ref_encoder(ref_future)
        u, h_new = self.decoder(z, hist_w, h)
        return u, h_new, z

    def actor_task_params(self):
        return list(self.task_encoder.parameters()) + list(self.decoder.parameters())

    def actor_ref_params(self):
        return list(self.ref_encoder.parameters()) + list(self.decoder.parameters())


class TaskInference(nn.Module):
    """独立部署模块：只含任务编码器、共享解码器（含 GRU）、白名单索引和动作仿射参数。

    不含参考编码器、世界模型、critic、时钟或任何 MuJoCo 对象。
    输入为完整 36 维历史张量，白名单筛选在模块内部完成，便于做外层隔离审计。
    """

    def __init__(self, task_encoder, decoder, action_center, action_half):
        super().__init__()
        import copy
        self.task_encoder = copy.deepcopy(task_encoder)
        self.decoder = copy.deepcopy(decoder)
        self.register_buffer('whitelist_idx', torch.tensor(WHITELIST_IDX, dtype=torch.long))
        self.register_buffer('action_center', torch.tensor(action_center, dtype=torch.float32))
        self.register_buffer('action_half', torch.tensor(action_half, dtype=torch.float32))
        self.register_buffer('standing_ctrl', torch.tensor(HOME_Q, dtype=torch.float32))

    def forward(self, hist36, intent, h):
        hist_w = torch.index_select(hist36, -1, self.whitelist_idx)
        z = self.task_encoder(intent, hist_w)
        u, h_new = self.decoder(z, hist_w, h)
        return u, h_new

    def ctrl_from_u(self, u):
        return u * self.action_half + self.action_center


def export_task_inference(policy, action_center, action_half, path=None):
    inf = TaskInference(policy.task_encoder, policy.decoder, action_center, action_half)
    if path is not None:
        torch.save({
            'kind': 'J94-task-inference-v1',
            'model': inf.state_dict(),
            'whitelist_idx': [int(v) for v in WHITELIST_IDX],
            'contains_ref_encoder': False, 'contains_world_model': False, 'contains_critic': False,
        }, path)
    return inf


def load_task_inference(path, map_location='cpu'):
    payload = torch.load(path, map_location=map_location, weights_only=True)
    sd = payload['model']
    action_center = sd['action_center'].cpu().numpy()
    action_half = sd['action_half'].cpu().numpy()
    inf = TaskInference(TaskEncoder(), SharedDecoder(), action_center, action_half)
    inf.load_state_dict(sd)
    return inf, payload


# ---------------------------------------------------------------------------
# Batched pure-torch controller state machine. Identical logic for training
# (imagination & collection) and evaluation (B=1 numpy wrapper below).
# ---------------------------------------------------------------------------

def init_cstate(inf, obs0_36, target_rad, speed_mps, fixed_intent=False):
    """obs0_36: (B,36) tensor; target_rad, speed_mps: (B,) tensors. Returns controller state dict."""
    B = obs0_36.shape[0]
    dev, dt = obs0_36.device, obs0_36.dtype
    hist = obs0_36[:, None, :].repeat(1, 10, 1)
    h = torch.zeros(B, GRU_DIM, device=dev, dtype=dt)
    yaw_est = torch.zeros(B, device=dev, dtype=dt)
    fifo = inf.standing_ctrl.to(dev, dt)[None, None, :].repeat(B, 4, 1)
    go = torch.full((B,), float(fixed_intent), device=dev, dtype=dt)
    target_rad_t = torch.as_tensor(target_rad, device=dev, dtype=dt).reshape(B)
    speed_t = torch.as_tensor(speed_mps, device=dev, dtype=dt).reshape(B)
    return dict(hist=hist, h=h, yaw_est=yaw_est, fifo=fifo, go=go,
                target_rad=target_rad_t, speed=speed_t, fixed_intent=bool(fixed_intent))


def cstate_from_episode_prefix(inf, obs_ep, ctrl_sent_ep, go_ep, t0_indices, target_rad, speed_mps,
                               fixed_intent=False, device='cpu'):
    """Rebuild pre-action controller state at step t0 for a batch of starts.

    obs_ep: list of B numpy arrays (L_e, 36) of noisy observation frames BEFORE each action step of that episode.
    ctrl_sent_ep: list of B numpy arrays (L_e, 8) physical executed actuator commands per step of that episode.
    go_ep: list of B numpy arrays (L_e,) external go latch input at each step (or latched go) for each episode.
    Never crosses episode boundaries (indices clamped to 0 of that episode, GRU & estimator start at reset).
    """
    B = len(t0_indices)
    dev = device
    obs_arr = torch.tensor(np.stack([np.asarray(o, dtype=np.float32) for o in obs_ep]), device=dev)
    # Build hist BEFORE step t0 (frames t0-10 .. t0-1, padded at front with obs[0])
    hist_rows = []
    yaw_rows = []
    fifo_rows = []
    h = torch.zeros(B, GRU_DIM, device=dev)
    # stack obs into padded tensor (B, Lmax, 36)
    Lmax = max(max(int(t) for t in t0_indices), 1)
    obs_pad = torch.zeros(B, Lmax, 36, device=dev)
    for b in range(B):
        o = torch.tensor(np.asarray(obs_ep[b], dtype=np.float32), device=dev)
        Lb = min(o.shape[0], Lmax)
        obs_pad[b, :Lb] = o[:Lb]
        if Lb < Lmax:
            obs_pad[b, Lb:] = o[Lb - 1]
    t0_t = torch.tensor(t0_indices, dtype=torch.long, device=dev)
    # run GRU over obs_pad[:, 0..max_t0-1] sequentially, recording h BEFORE each step
    max_t0 = int(max(t0_indices)) if B else 0
    h_before = [h]
    cur_h = h
    for k in range(max_t0):
        w_k = torch.index_select(obs_pad[:, k], -1, inf.whitelist_idx)
        cur_h = inf.decoder.gru(w_k, cur_h)
        h_before.append(cur_h)
    h_stack = torch.stack(h_before, dim=1)  # (B, max_t0+1, 64)
    h_init = h_stack.gather(1, t0_t[:, None, None].expand(-1, 1, GRU_DIM)).squeeze(1)

    # yaw_est BEFORE step t0: integrate obs 0..t0-1
    yaw_t = torch.zeros(B, device=dev)
    yaw_before = [yaw_t]
    for k in range(max_t0):
        yaw_t = YawEstimator.step_torch(yaw_t, obs_pad[:, k])
        yaw_before.append(yaw_t)
    yaw_init = torch.stack(yaw_before, dim=1).gather(1, t0_t[:, None]).squeeze(1)

    for b in range(B):
        t = int(t0_indices[b])
        o_np = np.asarray(obs_ep[b], dtype=np.float32)
        if t == 0:
            hrow = np.repeat(o_np[:1], 10, axis=0)
        elif t < 10:
            pad_n = 10 - t
            hrow = np.concatenate([np.repeat(o_np[:1], pad_n, axis=0), o_np[:t]], axis=0)
        else:
            hrow = o_np[t - 10:t].copy()
        hist_rows.append(hrow)
        # physical FIFO of last 3 pre-delay commands: approximate by executed ctrl_sent for delay=0 (exact when delay=0)
        c_np = np.asarray(ctrl_sent_ep[b], dtype=np.float32)
        fifo_h = []
        stand = np.array(HOME_Q, dtype=np.float32)
        for k_off in (-4, -3, -2, -1):
            j = t + k_off
            fifo_h.append(c_np[j] if 0 <= j < c_np.shape[0] else stand)
        fifo_rows.append(fifo_h)

    hist_init = torch.tensor(np.stack(hist_rows), device=dev)
    fifo_init = torch.tensor(np.stack(fifo_rows), device=dev)
    go_t = torch.tensor(np.array([float(go_ep[b][min(int(t0_indices[b]), len(go_ep[b]) - 1)])
                                  for b in range(B)], dtype=np.float32), device=dev)
    if fixed_intent:
        go_t = torch.ones_like(go_t)
    return dict(hist=hist_init, h=h_init, yaw_est=yaw_init, fifo=fifo_init, go=go_t,
                target_rad=torch.as_tensor(target_rad, device=dev, dtype=torch.float32).reshape(-1).expand(B).clone(),
                speed=torch.as_tensor(speed_mps, device=dev, dtype=torch.float32).reshape(-1).expand(B).clone(),
                fixed_intent=bool(fixed_intent))


def step_cstate(inf, cstate, obs36, go_ext, ctrl_to_u_center, ctrl_to_u_half, delay_steps=0,
                exploration_std=0.0, generator=None, push_obs=True, interface='task', ref_future=None):
    """Advance controller by one control step given current observation obs36 (B,36) and external go (B,).

    Returns (u_policy_raw, u_exec_norm, ctrl_sent_phys, u_sent_norm_for_wm, next_cstate).
    - hist: pushes obs36 if push_obs=True (at reset history is 10x obs0; pushing identical obs0 leaves it unchanged).
    - go latch: monotonically OR of go_ext (and fixed_intent flag already in cstate['go']).
    - delay FIFO: physical command queue initialized to standing HOME; executed command at index 3-delay.
    - exploration noise: added ONLY if exploration_std>0, clipped to [-1,1].
    """
    hist = torch.cat([cstate['hist'][:, 1:, :], obs36[:, None, :]], dim=1) if push_obs else cstate['hist']
    yaw_est = YawEstimator.step_torch(cstate['yaw_est'], obs36)
    go = torch.clamp(cstate['go'] + go_ext, 0.0, 1.0)
    intent = torch.stack([cstate['speed'], torch.sin(cstate['target_rad'] - yaw_est),
                          torch.cos(cstate['target_rad'] - yaw_est), go], dim=-1)
    if interface == 'ref':
        hist_w_all = torch.index_select(hist, -1, inf.whitelist_idx)
        if hasattr(inf, 'forward_ref'):
            u_raw, h_new, _ = inf.forward_ref(ref_future, hist_w_all, cstate['h'])
        else:
            z = inf.ref_encoder(ref_future)
            u_raw, h_new = inf.decoder(z, hist_w_all, cstate['h'])
    elif hasattr(inf, 'forward_task'):
        hist_w_all = torch.index_select(hist, -1, inf.whitelist_idx)
        u_raw, h_new, _ = inf.forward_task(intent, hist_w_all, cstate['h'])
    else:
        u_raw, h_new = inf(hist, intent, cstate['h'])
    if exploration_std > 0:
        noise = torch.randn(u_raw.shape, device=u_raw.device, dtype=u_raw.dtype, generator=generator) * exploration_std
        u_exec = torch.clamp(u_raw + noise, -1.0, 1.0)
    else:
        u_exec = u_raw
    ctrl_target = inf.ctrl_from_u(u_exec) if hasattr(inf, 'ctrl_from_u') else (u_exec * ctrl_to_u_half.to(u_exec) + ctrl_to_u_center.to(u_exec))
    fifo_new = torch.cat([cstate['fifo'][:, 1:, :], ctrl_target[:, None, :]], dim=1)
    if isinstance(delay_steps, int):
        ctrl_sent = fifo_new[:, 3 - delay_steps, :]
    else:
        # tensor (B,) integer delays
        idx = (3 - delay_steps.long())[:, None, None].expand(-1, 1, 8)
        ctrl_sent = torch.gather(fifo_new, 1, idx).squeeze(1)
    u_sent_norm = (ctrl_sent - ctrl_to_u_center.to(ctrl_sent)) / ctrl_to_u_half.to(ctrl_sent)
    nc = dict(hist=hist, h=h_new, yaw_est=yaw_est, fifo=fifo_new, go=go,
              target_rad=cstate['target_rad'], speed=cstate['speed'], fixed_intent=cstate['fixed_intent'])
    return u_raw, u_exec, ctrl_sent, u_sent_norm, nc, intent


class NumpyTaskController:
    """外层包装器：把单个 MuJoCo 环境接入同一个纯 torch 控制器，不读取任何仿真真值。"""

    def __init__(self, inf, action_center, action_half, target_deg=90.0, speed_mps=0.5, fixed_intent=False, device='cpu'):
        self.inf = inf.to(device).eval()
        for p in self.inf.parameters():
            p.requires_grad_(False)
        self.center = torch.tensor(action_center, dtype=torch.float32, device=device)
        self.half = torch.tensor(action_half, dtype=torch.float32, device=device)
        self.target_rad = np.deg2rad(float(target_deg))
        self.speed = float(speed_mps)
        self.fixed_intent = bool(fixed_intent)
        self.device = device
        self.cs = None

    def reset(self, obs0):
        t0 = torch.tensor(np.asarray(obs0, dtype=np.float32)[None], device=self.device)
        self.cs = init_cstate(self.inf, t0, self.target_rad, self.speed, self.fixed_intent)
        self.last_go = self.cs['go'].item()

    def step(self, obs36, go_ext=False, delay_steps=0):
        t = torch.tensor(np.asarray(obs36, dtype=np.float32)[None], device=self.device)
        g = torch.tensor([float(go_ext)], device=self.device)
        with torch.no_grad():
            u_raw, u_exec, ctrl_sent, u_sent, self.cs, _ = step_cstate(
                self.inf, self.cs, t, g, self.center, self.half, delay_steps=delay_steps)
        self.last_go = float(self.cs['go'][0].item())
        return (u_raw[0].cpu().numpy().copy(), u_exec[0].cpu().numpy().copy(),
                ctrl_sent[0].cpu().numpy().copy(), u_sent[0].cpu().numpy().copy(),
                self.cs['yaw_est'][0].item(), intent_np(self.cs['target_rad'][0].item(),
                                                      self.cs['speed'][0].item(),
                                                      self.cs['yaw_est'][0].item(), self.last_go))


def intent_np(target_rad, speed, yaw_est, go):
    return np.array([speed, np.sin(target_rad - yaw_est), np.cos(target_rad - yaw_est), float(go)], dtype=np.float32)
