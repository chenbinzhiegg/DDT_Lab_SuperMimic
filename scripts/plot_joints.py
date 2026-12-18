"""从挑战实验目录或旧示范 NPZ 绘制关节目标、实测角度与接触。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(path, output):
    file = path / "reference.npz" if path.is_dir() else path
    with np.load(file, allow_pickle=False) as data:
        target, q = data["control"], data["qpos"]
        dt, step = float(data["dt"]), float(data["control_dt"])
        contact = data["contact"]
    t = np.arange(len(q)) * step
    fig, axes = plt.subplots(4, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle(f"D1H    /    {path.stem}    /    MuJoCo")
    for j, name in enumerate(("Hip", "Thigh", "Calf")):
        for side, label in enumerate(("Left", "Right")):
            k = j + side * 4
            ax = axes[j, side]
            ax.step(t[:-1], np.degrees(target[:, k]), where="post",
                    color="#db7326", lw=1.2, label="Target")
            ax.plot(t, np.degrees(q[:, 7+k]), color="#007979", label="Measured")
            ax.set_ylabel(f"{label} {name} (deg)")
    axes[0, 0].legend(loc="upper left", ncol=2)
    axes[3, 0].plot(t, q[:, 2], label="Base", color="#007979")
    if path.is_dir():
        rows = np.loadtxt(path/"physics.csv", delimiter=",", skiprows=1)
        axes[3, 0].plot(rows[:, 0], rows[:, 3], label="Lower wheel bottom", color="#db7326")
    axes[3, 0].set_ylabel("Height (m)")
    axes[3, 0].legend()
    axes[3, 1].fill_between((np.arange(len(contact))+1)*dt, contact.astype(float),
                            step="pre", color="#007979")
    axes[3, 1].set(yticks=[0, 1], yticklabels=["Air", "Contact"])
    for ax in axes.flat:
        ax.set_xlim(0, t[-1])
        ax.grid(alpha=.18)
    for ax in axes[3]:
        ax.set_xlabel("Time (s)")
    fig.savefig(output, dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.path, args.output)
