"""离线画图，只读取已经完成的实验目录。"""
import argparse
import json
from pathlib import Path
import torch
from .core import Agent, Windows, split


@torch.no_grad()
def plot(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = json.loads((folder/"config.json").read_text())
    if cfg["mode"] == "demo":
        data = torch.load(folder/"demo.pt", map_location="cpu", weights_only=True)
        label = "Synthetic | no robot simulation"
    elif cfg["data"]:
        data = torch.load(cfg["data"], map_location="cpu", weights_only=True)
        label = "Held-out data"
    else:
        raise ValueError("请选择 demo、world 或 policy 的实验目录")
    ck = torch.load(cfg["resume"] if cfg["mode"] == "eval" else folder/"last.pt", map_location="cpu", weights_only=True)
    m = Agent(ck["width"])
    m.load_state_dict(ck["model"])
    torch.manual_seed(cfg["seed"])
    s, a, y, _ = Windows(split(data)[1], cfg["horizon"]).sample(cfg["batch"], "cpu")
    pred = m.rollout(s[:, 0], a)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    fig.suptitle(label+"   /   Open-loop prediction")
    t = range(1, a.size(1)+1)
    for ax, j, title in zip(axes.flat, (0, 5, 9, 22),
                            ("Forward speed (m/s)", "Yaw rate (rad/s)", "Height (m)", "Left wheel (rad/s)")):
        ax.plot(t, y[0, :, j], "o-", color="#057c78", label="Recorded")
        ax.plot(t, pred[0, :, j], "s--", color="#dc6b30", label="Predicted")
        ax.set(title=title, xlabel="Steps ahead")
        ax.grid(alpha=.18)
    axes[0, 0].legend()
    fig.savefig(folder/"prediction.png", dpi=150)
    print(folder/"prediction.png")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    fig.suptitle(label+"   /   Mean absolute error")
    for ax, j, title in zip(axes.flat, (0, 5, 9, 22),
                            ("Forward speed (m/s)", "Yaw rate (rad/s)", "Height (m)", "Left wheel (rad/s)")):
        ax.plot(t, (pred-y).abs().mean(0)[:, j], "o-", color="#057c78")
        ax.set(title=title, xlabel="Steps ahead", ylim=(0, None))
        ax.grid(alpha=.18)
    fig.savefig(folder/"mae.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    plot(p.parse_args().folder)
