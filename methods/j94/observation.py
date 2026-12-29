import numpy as np
import torch

# Actuator / JOINTS order:
# 0 FL_hip, 1 FL_thigh, 2 FL_calf, 3 FL_foot, 4 FR_hip, 5 FR_thigh, 6 FR_calf, 7 FR_foot
# MuJoCo qpos[7:15] and qvel[6:14] follow this exact order.
HOME_Q = np.array([0.0, 0.8, -1.5, 0.0, 0.0, 0.8, -1.5, 0.0], dtype=np.float64)
LEG_ACT_IDX = [0, 1, 2, 4, 5, 6]
WHEEL_ACT_IDX = [3, 7]
LEG_QPOS_FLAT = [7, 8, 9, 11, 12, 13]

OBS_DIM = 36
HIST = 10
ACTION_DIM = 8

SCALE_NP = np.array([0.25] * 3 + [1.0] * 3 + [2.0, 2.0, 0.25] + [1.0] * 8 + [0.05] * 8 + [1.0] * 8 + [1.0, 1.0] + [2.0], dtype=np.float64)
NOISE_HW_NP = np.array([0.2, 0.2, 0.2, 0.05, 0.05, 0.05, 0.0, 0.0, 0.0] + [0.01] * 8 + [1.5] * 8 + [0.0] * 10 + [0.02], dtype=np.float64)
assert SCALE_NP.shape == (36,) and NOISE_HW_NP.shape == (36,)

# Whitelist: body angular velocity (0:3), projected gravity (3:6), observable joint pos/vel (9:25),
# last action (25:33), protocol height (35). Explicitly excludes commands (6:9) and phase (33:35).
WHITELIST_IDX = np.array(list(range(0, 6)) + list(range(9, 33)) + [35], dtype=np.int64)
MASKED_IDX = np.array([6, 7, 8, 33, 34], dtype=np.int64)
WHITELIST_DIM = len(WHITELIST_IDX)  # 31


def channel_table():
    names = []
    for i, n in enumerate(('wx', 'wy', 'wz')):
        names.append((i, f'base_ang_vel.{n}', 'rad/s', 0.25, 0.2, True))
    for i, n in enumerate(('gx', 'gy', 'gz')):
        names.append((3 + i, f'projected_gravity.{n}', '1', 1.0, 0.05, True))
    for i, (n, s) in enumerate((('cmd_vx', 2.0), ('cmd_vy', 2.0), ('cmd_wz', 0.25))):
        names.append((6 + i, f'velocity_commands.{n}', 'm/s or rad/s', s, 0.0, False))
    jn = ['fl_hip', 'fl_thigh', 'fl_calf', 'fl_foot', 'fr_hip', 'fr_thigh', 'fr_calf', 'fr_foot']
    for i, n in enumerate(jn):
        names.append((9 + i, f'joint_pos_rel_without_wheel.{n}', 'rad', 1.0, 0.01, True))
    for i, n in enumerate(jn):
        names.append((17 + i, f'joint_vel.{n}', 'rad/s', 0.05, 1.5, True))
    for i, n in enumerate(jn):
        names.append((25 + i, f'last_action.{n}', 'raw action', 1.0, 0.0, True))
    names.append((33, 'phase.sin', '1', 1.0, 0.0, False))
    names.append((34, 'phase.cos', '1', 1.0, 0.0, False))
    names.append((35, 'base_pos_z', 'm', 2.0, 0.02, True))
    return [dict(index=i, name=n, unit=u, scale=s, noise_halfwidth=h, whitelist=w) for i, n, u, s, h, w in names]


def compute_action_bounds(model):
    low = np.array(model.jnt_range[1:9, 0], dtype=np.float64)
    high = np.array(model.jnt_range[1:9, 1], dtype=np.float64)
    center = np.zeros(8, dtype=np.float64)
    half = np.zeros(8, dtype=np.float64)
    for j in LEG_ACT_IDX:
        center[j] = 0.5 * (low[j] + high[j])
        half[j] = 0.5 * (high[j] - low[j])
    for j in WHEEL_ACT_IDX:
        center[j] = 0.0
        half[j] = 30.0
    return center, half, low, high


class ActionMap:
    """常数仿射映射：tanh 输出 u ∈ [-1,1]^8 -> 合法关节位置/轮速目标。"""

    def __init__(self, model):
        self.center, self.half, self.low, self.high = compute_action_bounds(model)
        self.center_t = torch.tensor(self.center, dtype=torch.float32)
        self.half_t = torch.tensor(self.half, dtype=torch.float32)

    def u_to_ctrl(self, u):
        if torch.is_tensor(u):
            return u * self.half_t.to(u.device, u.dtype) + self.center_t.to(u.device, u.dtype)
        return np.asarray(u) * self.half + self.center

    def ctrl_to_u(self, ctrl):
        if torch.is_tensor(ctrl):
            return (ctrl - self.center_t.to(ctrl.device, ctrl.dtype)) / self.half_t.to(ctrl.device, ctrl.dtype)
        return (np.asarray(ctrl) - self.center) / self.half

    def clip_u(self, u):
        return np.clip(u, -1.0, 1.0) if not torch.is_tensor(u) else torch.clamp(u, -1.0, 1.0)


def build_frame_np(d, last_u, speed_cmd=0.5, noise_u=None, gyro_bias_z=0.0, cycle_s=3.0, step_idx=0):
    """构建物理值 -> 物理加噪 -> [-100,100] 截断 -> 缩放的 36 维 EGG 帧。返回缩放后帧。"""
    R = d.xmat[1].reshape(3, 3)
    w = np.asarray(d.qvel[3:6], dtype=np.float64).copy()
    w[2] += gyro_bias_z
    grav = -R[2]
    q_rel = np.array(d.qpos[7:15], dtype=np.float64) - HOME_Q
    q_rel[3] = 0.0
    q_rel[7] = 0.0  # wheel position slots zero before noise (IsaacLab joint_pos_rel_without_wheel)
    dq = np.array(d.qvel[6:14], dtype=np.float64)
    phase_t = step_idx * 0.02
    phys = np.concatenate([
        w,
        grav,
        [speed_cmd, 0.0, 0.0],
        q_rel,
        dq,
        np.asarray(last_u, dtype=np.float64),
        [np.sin(2 * np.pi * phase_t / cycle_s), np.cos(2 * np.pi * phase_t / cycle_s)],
        [d.qpos[2]],
    ])
    if noise_u is not None:
        phys = phys + np.asarray(noise_u, dtype=np.float64) * NOISE_HW_NP
    phys = np.clip(phys, -100.0, 100.0)
    return np.asarray(phys * SCALE_NP, dtype=np.float32)


def whitelist_np(obs36):
    return np.asarray(obs36)[..., WHITELIST_IDX]


def build_frame_torch(s, speed_cmd_t, last_u=None):
    """从世界模型预测状态 s (B,68) 构造解析观测头（相位列置零，因策略白名单屏蔽）。"""
    if last_u is None:
        last_u = s[:, 28:36]
    w = s[:, 10:13]
    g = s[:, 4:7]
    legq = s[:, 14:20]  # FL hip,thigh,calf, FR hip,thigh,calf
    q8 = torch.stack([
        legq[:, 0], legq[:, 1], legq[:, 2], torch.zeros_like(legq[:, 0]),
        legq[:, 3], legq[:, 4], legq[:, 5], torch.zeros_like(legq[:, 0]),
    ], dim=-1) - torch.tensor(HOME_Q, device=s.device, dtype=s.dtype)
    dq8 = s[:, 20:28]
    z = s[:, 13:14]
    B = s.shape[0]
    cmd = torch.stack([speed_cmd_t * 2.0, torch.zeros_like(speed_cmd_t), torch.zeros_like(speed_cmd_t)], dim=-1)
    phase = torch.zeros(B, 2, device=s.device, dtype=s.dtype)
    scale = torch.tensor(SCALE_NP, device=s.device, dtype=s.dtype)
    return torch.cat([w * 0.25, g, cmd, q8, dq8 * 0.05, last_u, phase, z * 2.0], dim=-1)


def noise_scaled_torch(B, device, dtype, generator=None, active=True):
    if not active:
        return torch.zeros(B, 36, device=device, dtype=dtype)
    hw = torch.tensor(NOISE_HW_NP, device=device, dtype=dtype)
    sc = torch.tensor(SCALE_NP, device=device, dtype=dtype)
    u = torch.rand(B, 36, device=device, dtype=dtype, generator=generator) * 2.0 - 1.0
    return u * hw * sc


class YawEstimator:
    """仅用缩放后的陀螺与重力投影估计相对解缠航向（与训练想象一致，torch/numpy 可微/兼容）。"""

    def __init__(self):
        self.yaw = 0.0

    def reset(self):
        self.yaw = 0.0

    def update_np(self, obs36, dt=0.02):
        gyro = obs36[0:3] / SCALE_NP[0:3]
        grav = obs36[3:6]
        up = -grav / (np.linalg.norm(grav) + 1e-8)
        self.yaw = float(self.yaw + dt * np.dot(gyro, up))
        return self.yaw

    @staticmethod
    def step_torch(yaw_est, obs36, dt=0.02):
        gyro = obs36[..., 0:3] / 0.25
        grav = obs36[..., 3:6]
        up = -grav / (torch.norm(grav, dim=-1, keepdim=True) + 1e-8)
        return yaw_est + dt * torch.sum(gyro * up, dim=-1)


class ObsHistory:
    """10 帧历史；reset 时以首帧复制填满（对应 IsaacLab CircularBuffer 首次 push 填满行为）。"""

    def __init__(self, hist=HIST):
        self.hist = hist
        self.frames = None

    def reset(self, obs36):
        o = np.asarray(obs36, dtype=np.float64)
        self.frames = np.repeat(o[None, :], self.hist, axis=0)

    def push(self, obs36):
        if self.frames is None:
            self.reset(obs36)
            return
        self.frames[:-1] = self.frames[1:]
        self.frames[-1] = obs36

    def whitelisted_np(self):
        return whitelist_np(self.frames)

    def masked36_np(self):
        m = self.frames.copy()
        m[:, MASKED_IDX] = 0.0
        return m


class DelayQueue:
    """物理命令 FIFO（延迟 0/1/2/3 控制步）；FIFO 初值为站姿，不暴露给策略。"""

    def __init__(self, max_delay=3, initial=None):
        self.max_delay = max_delay
        self.initial = np.array(initial if initial is not None else HOME_Q, dtype=np.float64)
        self.reset()

    def reset(self):
        self.q = [self.initial.copy() for _ in range(self.max_delay + 1)]

    def push_and_get(self, ctrl, delay_steps):
        self.q.append(np.asarray(ctrl, dtype=np.float64).copy())
        self.q.pop(0)
        return self.q[-(int(delay_steps) + 1)].copy()
