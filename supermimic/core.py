"""D1H 平地速度任务。所有运算保留最后一维为特征，支持任意批量。"""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

# v_xyz, omega_xyz, gravity_xyz, z, q_leg(6), dq_leg(6), wheel_speed(2)
SCALE = [1] * 3 + [3] * 3 + [1] * 3 + [0.45] + [1] * 6 + [8] * 6 + [20] * 2
LIMIT = [1, 1, 1, 4] * 2  # 原始动作，环境内再乘位置/速度比例


def mlp(n, width, out):
    return nn.Sequential(
        nn.Linear(n, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, out),
    )


class Agent(nn.Module):
    def __init__(self, width=256, residual=False):
        super().__init__()
        self.width = width
        self.residual = residual
        self.register_buffer("scale", torch.tensor(SCALE))
        self.register_buffer("limit", torch.tensor(LIMIT, dtype=torch.float))
        self.world = mlp(32, width, 24)
        self.actor = mlp(26, width, 8)
        self.critic = mlp(26, width, 1)
        for net in (self.world, self.actor):
            nn.init.normal_(net[-1].weight, std=0.002)
            nn.init.zeros_(net[-1].bias)
        self.target = deepcopy(self.critic).requires_grad_(False)

    def features(self, s, goal):
        return torch.cat((s / self.scale, goal), -1)

    def act(self, s, goal):
        a = self.limit * self.actor(self.features(s, goal)).tanh()
        if self.residual:
            # Restrict learned corrections to wheel speeds, at most 1 rad/s per wheel.
            a = balance(s, goal) + a * (self.limit > 1) * 0.05
            return torch.clamp(a, -self.limit, self.limit)
        return a

    def predict(self, s, action):
        x = torch.cat((s / self.scale, action / self.limit), -1)
        y = s + self.world(x) * self.scale
        return torch.cat((y[..., :6], F.normalize(y[..., 6:9], dim=-1), y[..., 9:]), -1)

    def rollout(self, s, actions):
        # 只在第一步读取真实状态，后续使用自己的预测
        states = []
        for a in actions.unbind(1):
            s = self.predict(s, a)
            states.append(s)
        return torch.stack(states, 1)


def reward(s, action, goal):
    speed = (s[:, 0] - goal[:, 0]).square()
    turn = (s[:, 5] - goal[:, 1]).square()
    upright = (s[:, 8] + 1).square() + s[:, 6:8].square().sum(-1)
    return (
        torch.exp(-4 * speed)
        + 0.5 * torch.exp(-4 * turn)
        - 2 * upright
        - 8 * (s[:, 9] - 0.45).square()
        - 0.01 * action.square().mean(-1)
    )


def update(loss, net, opt):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return float(norm)


def improve(m, s, goal, horizon, actor_opt, critic_opt, gamma=0.98):
    # 冻结物理模型的参数，但不能用 no_grad 包住 predict，否则动作梯度会中断。
    m.world.requires_grad_(False)
    try:
        inputs, rewards = [], []
        for _ in range(horizon):
            inputs.append(m.features(s, goal).detach())
            a = m.act(s, goal)
            s = m.predict(s, a)
            rewards.append(reward(s, a, goal))
        # 末端价值补偿有限推演长度。倒序递推折扣回报。
        ret = m.target(m.features(s, goal)).squeeze(-1)
        targets = []
        for r in reversed(rewards):
            ret = r + gamma * ret
            targets.append(ret.detach())
        loss = -ret.mean()
        norm = update(loss, m.actor, actor_opt)
    finally:
        m.world.requires_grad_(True)
    value = m.critic(torch.cat(inputs)).squeeze(-1)
    err = F.smooth_l1_loss(value, torch.cat(targets[::-1]))
    update(err, m.critic, critic_opt)
    with torch.no_grad():
        for dst, src in zip(m.target.parameters(), m.critic.parameters()):
            dst.lerp_(src, 0.02)
    return {
        "imagined_return": -loss.item(),
        "actor_grad": norm,
        "critic_loss": err.item(),
    }


class Windows:
    """CPU 回放。每行对应一个独立环境，不允许窗口穿越自动重置。"""

    def __init__(self, data, horizon):
        self.data, self.h = data, horizon
        if data["done"].size(1) < horizon:
            raise ValueError("采集步数必须大于等于推演长度")
        valid = ~data["done"].unfold(1, horizon, 1).any(-1)
        self.ids = valid.nonzero()
        if not len(self.ids):
            raise ValueError("没有连续有效片段，检查终止条件或缩短 horizon")

    def sample(self, batch, device):
        env, start = self.ids[torch.randint(len(self.ids), (batch,))].T
        t = start[:, None] + torch.arange(self.h)
        return tuple(
            self.data[k][env[:, None], t].to(device) for k in ("s", "a", "next", "goal")
        )


def split(data):
    n = len(data["s"])
    if n < 2:
        raise ValueError("至少需要两个并行环境以隔离验证数据")
    cut = n - max(1, n // 5)
    return (
        {k: v[:cut] for k, v in data.items()},
        {k: v[cut:] for k, v in data.items()},
    )


@torch.no_grad()
def evaluate(m, batch):
    s, a, y, _ = batch
    error = (m.rollout(s[:, 0], a) - y).abs()
    return {
        f"{key}_mae_{i + 1}": error[:, i, j].mean().item()
        for i in sorted({0, 4, 7, 9, a.size(1) - 1})
        if i < a.size(1)
        for key, j in (("vx", 0), ("yaw_rate", 5), ("height", 9), ("wheel_L", 22))
    }


def balance(s, goal):
    """MuJoCo 平地反馈基线。前倾时追赶重心，差速分量控制偏航。"""
    v, w = goal.unbind(-1)
    forward = (
        v / 0.087 + 100 * (s[..., 6] + 0.01) + 12 * s[..., 4] + 55 * (s[..., 0] - v)
    )
    diff = 3.15 * w + 0.8 * (w - s[..., 5])
    z = torch.zeros_like(v)
    return torch.stack(
        (z, z, z, (forward - diff) / 5, z, z, z, (forward + diff) / 5), -1
    ).clamp(-4, 4)
