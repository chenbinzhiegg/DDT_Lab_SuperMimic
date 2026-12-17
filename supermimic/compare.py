"""用同一命令行比较多个 play 实验。"""
import json
import sys
from pathlib import Path


def compare(folders):
    signature = None
    print("run\tseed\tvx MAE\tyaw MAE\tterminations/1k")
    for folder in folders:
        cfg = json.loads((folder/"config.json").read_text())
        sig = (cfg["envs"], cfg["steps"], cfg["seed"], cfg.get("legacy_flat", False))
        if cfg["mode"] != "play" or signature not in (None, sig):
            raise ValueError("需使用相同 envs、steps、seed、执行器 的 play 结果")
        signature = sig
        r = json.loads((folder/"metrics.jsonl").read_text().splitlines()[-1])
        print(f"{folder.name}\t{cfg['seed']}\t{r['vx_mae']:.4f}\t"
              f"{r['yaw_rate_mae']:.4f}\t{r['term_per_1000']:.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("python -m supermimic.compare 评估目录1 评估目录2")
    compare(map(Path, sys.argv[1:]))
