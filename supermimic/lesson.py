"""第一课：一条梯度如何穿过一个冻结的模型。"""
import torch


def lesson():
    w = torch.tensor(2., requires_grad=True)
    opt = torch.optim.SGD([w], lr=.1)
    print("轮次  更新前力度  预测高度  损失       梯度       更新后力度")
    for i in range(5):
        opt.zero_grad()
        height = 2*w
        loss = (height-10)**2
        loss.backward()
        old = w.item()
        opt.step()
        print(f"{i:3} {old:10.4f} {height.item():9.4f} {loss.item():9.5f} "
              f"{w.grad.item():10.5f} {w.item():10.5f}")


def synthetic(n, steps):
    # 人工定义的可预测小系统，用于检查训练代码。没有轮地接触或真实刚体动力学。
    s = torch.zeros(n, 24)
    s[:, 8:10] = torch.tensor([-1., .45])
    goal = torch.rand(n, 2)*2-1
    rows = []
    for _ in range(steps):
        a = torch.randn(n, 8)*.25
        a[:, 3] += goal[:, 0]-goal[:, 1]
        a[:, 7] += goal[:, 0]+goal[:, 1]
        y = s.clone()
        y[:, 22:] = .7*s[:, 22:] + 1.5*a[:, [3, 7]]
        y[:, 0] = .8*s[:, 0] + .02*y[:, 22:].sum(-1)
        y[:, 5] = .8*s[:, 5] + .02*(y[:, 23]-y[:, 22])
        y[:, 9] = .45 + .02*a[:, 1]
        rows.append((s, a, y, goal, torch.zeros(n, dtype=torch.bool)))
        s = y
    return {k: torch.stack(v, 1) for k, v in zip(("s", "a", "next", "goal", "done"), zip(*rows))}


if __name__ == "__main__":
    lesson()
