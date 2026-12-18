"""Identity checks for datasets, checkpoints and timed velocity references."""

import csv
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs/references/d1h_s_reference.csv"


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_reference(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        if next(rows, None) != [
            "t_s",
            "vx_m_s",
            "yaw_rate_rad_s",
            "x_m",
            "y_m",
            "yaw_rad",
        ]:
            raise ValueError("参考轨迹 CSV 表头错误")
        ref = torch.tensor(
            [[float(z) for z in row] for row in rows], dtype=torch.float64
        )
    if ref.ndim != 2 or ref.shape[1] != 6 or len(ref) < 2 or not ref.isfinite().all():
        raise ValueError("参考轨迹缺少数据或含无效数值")
    if (ref[:, 0] - torch.arange(len(ref), dtype=ref.dtype) / 50).abs().max() > 1e-6:
        raise ValueError("轨迹必须从 0 开始且间隔 20 ms")
    if ref[:, 1:3].abs().max() > 1.00001 or ref[0, 3:].abs().max() > 1e-6:
        raise ValueError("速度超出 [-1,1] 或初始位姿非零")
    yaw = ref[:-1, 5] + 0.01 * ref[:-1, 2]
    delta = (
        torch.stack((ref[:-1, 1] * yaw.cos(), ref[:-1, 1] * yaw.sin(), ref[:-1, 2]), 1)
        * 0.02
    )
    if (ref[:, 3:].diff(dim=0) - delta).abs().max() > 1e-5:
        raise ValueError("指令与参考位姿不一致")
    return ref.float()


def identify(path, allow_unknown):
    # 同目录不同文件各自绑定 SHA，避免把临时替换的权重当作已认证的产物。
    manifest = path.with_suffix(".meta.json")
    if manifest.exists():
        info = json.loads(manifest.read_text())
        if info["sha256"] != fingerprint(path):
            raise ValueError(f"文件与元数据散列不符 {path}")
        return info["profile"]
    if allow_unknown:
        return None
    raise ValueError(
        f"{path} 缺少 .meta.json。旧文件先检查原 config.json，再显式使用 --trust-old"
    )


def resolve(a):
    profiles = [identify(p, a.trust_old) for p in (a.data, a.resume) if p]
    if a.mode == "demo":
        profiles.append("synthetic")
    elif a.mode in ("collect", "train", "play"):
        if a.backend == "mj":
            from .mj import asset

            profiles.append("mj-pd-v1:" + fingerprint(asset()))
        else:
            profiles.append("isaac-legacy" if a.legacy_flat else "isaac-current")
    known = set(profiles) - {None}
    if len(known) > 1:
        raise ValueError(f"数据/权重与仿真配置冲突 {known}")
    return next(iter(known), "unverified")


def validate(data):
    done = data["done"]
    if done.dtype != torch.bool or done.ndim != 2:
        raise ValueError("done 必须是 [环境, 时间] 布尔值")
    for key, dim in (("s", 24), ("next", 24), ("goal", 2), ("a", 8)):
        x = data[key]
        if (
            x.shape != (*done.shape, dim)
            or x.dtype != torch.float32
            or not torch.isfinite(x).all()
        ):
            raise ValueError(f"数据异常 {key}，期望有限 float32 [N,T,{dim}]")
