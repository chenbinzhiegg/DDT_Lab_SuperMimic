import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.j94.state import S_DIM, LEARNED_IDX, LEARNED_TORCH, shift_u_queue_torch
from methods.j94.observation import build_frame_torch

ACTION_IN = 8
CTX_DIM = 1
TRUNK_IN = S_DIM + ACTION_IN + CTX_DIM  # 77
LOAD_HEAD_OUT = 20 + 2 + 1  # 20 substep loads, 2 bearing logits, 1 window peak


class WorldModel(nn.Module):
    """三层 512 SiLU 可微世界模型；动力学为残差标准化状态预测，解析观测头与解析奖励头不重复计损失。"""

    def __init__(self, state_mean=None, state_std=None):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(TRUNK_IN, 512), nn.SiLU(),
            nn.Linear(512, 512), nn.SiLU(),
            nn.Linear(512, 512), nn.SiLU(),
        )
        self.state_head = nn.Linear(512, len(LEARNED_IDX))
        nn.init.normal_(self.state_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.state_head.bias)
        self.term_head = nn.Linear(512, 1)
        nn.init.constant_(self.term_head.bias, -4.0)
        self.load_net = nn.Sequential(nn.Linear(512, 128), nn.SiLU(), nn.Linear(128, LOAD_HEAD_OUT))
        nn.init.normal_(self.load_net[-1].weight, mean=0.0, std=0.01)
        with torch.no_grad():
            b = torch.zeros(LOAD_HEAD_OUT)
            b[:20] = -1.2
            b[22] = -0.5
            self.load_net[-1].bias.copy_(b)
        mean = np.zeros(S_DIM, dtype=np.float32) if state_mean is None else np.asarray(state_mean, dtype=np.float32)
        std = np.ones(S_DIM, dtype=np.float32) if state_std is None else np.asarray(state_std, dtype=np.float32)
        std = np.where(std < 1e-4, 1.0, std).astype(np.float32)
        self.register_buffer('state_mean', torch.tensor(mean))
        self.register_buffer('state_std', torch.tensor(std))

    def set_normalization(self, mean, std):
        with torch.no_grad():
            self.state_mean.copy_(torch.tensor(np.asarray(mean, dtype=np.float32)))
            s = np.asarray(std, dtype=np.float32).copy()
            s[s < 1e-4] = 1.0
            self.state_std.copy_(torch.tensor(s))

    def normalize(self, s):
        return (s - self.state_mean) / self.state_std

    def denormalize(self, z):
        return z * self.state_std + self.state_mean

    def step(self, s, u_norm, ctx):
        """One differentiable transition s_{t+1}, termination logit/prob, and load predictions.

        s: (B,68), u_norm: (B,8) executed actuator command in normalized units, ctx: (B,1) context (mu-1)*10.
        """
        x = torch.cat([s, u_norm, ctx], dim=-1)
        h = self.trunk(x)
        z = self.normalize(s)
        dz = self.state_head(h)
        z_next_learned = z.index_select(-1, LEARNED_TORCH.to(s.device)) + dz
        z_next = torch.zeros_like(s)
        # place learned dims back via masked scatter (index_copy)
        z_next = z_next.index_copy(1, LEARNED_TORCH.to(s.device), z_next_learned)
        s_next = self.denormalize(z_next)
        # analytic shift of last-4 executed action queue
        uq_next = shift_u_queue_torch(s, u_norm)
        s_next = torch.cat([s_next[:, :28], uq_next, s_next[:, 60:]], dim=1)
        # normalize quaternion and gravity smoothly for manifold stability
        qn = F.normalize(s_next[:, 0:4], p=2, dim=-1, eps=1e-6)
        s_next = torch.cat([qn, s_next[:, 4:]], dim=1)
        logit = self.term_head(h).squeeze(-1)
        lout = self.load_net(h)
        sub_loads = F.softplus(lout[:, :20]).view(-1, 10, 2)  # units: 1000 N, >=0
        bearing_logits = lout[:, 20:22]
        peak_norm = F.softplus(lout[:, 22])  # units: 1000 N
        return s_next, logit, dict(sub_loads=sub_loads, bearing_logits=bearing_logits, peak_norm=peak_norm)


def analytic_obs_from_state(s, speed_mps_t):
    """o_bar from predicted state s; phase slots (33,34) set to 0 and masked out of policy input anyway."""
    return build_frame_torch(s, speed_mps_t)


def wm_window_loss(wm, s0, u_seq, ctx, target_s_seq, done_seq, loads_N_seq, supp_frac_seq, peak_N_seq):
    """k-step autoregressive window loss (k = u_seq.shape[1]).

    s0: (B,68), u_seq: (B,k,8), ctx: (B,1),
    target_s_seq: (B,k,68), done_seq: (B,k), loads_N_seq: (B,k,10,2), supp_frac_seq: (B,k,2), peak_N_seq: (B,k).
    """
    B, k = u_seq.shape[:2]
    s_hat = s0
    state_mse = 0.0
    term_bce = 0.0
    sub_huber = 0.0
    bear_bce = 0.0
    peak_huber = 0.0
    pred_states = []
    std = wm.state_std[LEARNED_TORCH.to(s0.device)]
    for j in range(k):
        s_hat, logit, aux = wm.step(s_hat, u_seq[:, j], ctx)
        pred_states.append(s_hat)
        z_err = (s_hat.index_select(-1, LEARNED_TORCH.to(s0.device)) -
                 target_s_seq[:, j].index_select(-1, LEARNED_TORCH.to(s0.device))) / std
        state_mse = state_mse + z_err.square().mean()
        term_bce = term_bce + F.binary_cross_entropy_with_logits(logit, done_seq[:, j].float())
        sub_huber = sub_huber + F.huber_loss(aux['sub_loads'], loads_N_seq[:, j] / 1000.0, delta=1.0)
        bear_bce = bear_bce + F.binary_cross_entropy_with_logits(aux['bearing_logits'], supp_frac_seq[:, j].float())
        peak_huber = peak_huber + F.huber_loss(aux['peak_norm'], peak_N_seq[:, j] / 1000.0, delta=1.0)
    div = float(k)
    state_mse = state_mse / div
    term_bce = term_bce / div
    sub_huber = sub_huber / div
    bear_bce = bear_bce / div
    peak_huber = peak_huber / div
    total = state_mse + term_bce + sub_huber + bear_bce + peak_huber  # three load terms each weight 1
    info = dict(total=float(total.detach()), state_mse=float(state_mse.detach()), term_bce=float(term_bce.detach()),
                sub_huber=float(sub_huber.detach()), bearing_bce=float(bear_bce.detach()), peak_huber=float(peak_huber.detach()))
    return total, info, torch.stack(pred_states, dim=1)


def compute_gae_lambda_targets(r_seq, d_seq, v_seq):
    """Paper Eq. 3 recursion on imagined transitions.

    r_seq, d_seq (predicted termination probability), v_seq: (B,H) tensors, all with grad enabled.
    Returns detached R_hat targets (B,H). Recursion starts from R_H = V_H (critic estimate at s_H).
    """
    B, H = r_seq.shape
    # v_seq columns 0..H-1 are V(s_1)..V(s_H)? Pass V(s_1)..V(s_H) of length H; last element is V_H.
    R_next = v_seq[:, H - 1]
    outs = []
    gamma, lam = 0.99, 0.95
    for t in range(H - 1, -1, -1):
        if t == H - 1:
            # R_{H-1} = r_H + gamma (1-d_H) ((1-lam) V_H + lam V_H) = r_H + gamma (1-d_H) V_H
            R = r_seq[:, t] + gamma * (1.0 - d_seq[:, t]) * R_next
        else:
            # V_{t+1} = value at s_{t+1} = v_seq[:, t] (since v_seq[:, j] = V(s_{j+1}))
            V_next = v_seq[:, t]
            R = r_seq[:, t] + gamma * (1.0 - d_seq[:, t]) * ((1.0 - lam) * V_next + lam * R_next)
        outs.append(R.detach())
        R_next = R.detach()
    return torch.stack(outs[::-1], dim=1)
