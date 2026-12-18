"""两台设备共用的 EGG 配置和只读资源校验，仅依赖标准库。"""
import hashlib
import json
import os
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/"configs/d1h.json").read_text())
FILES = json.loads((ROOT/"configs/egg-assets.json").read_text())
URDF = "d1h_description/urdf/robot.urdf"
LOCAL = ROOT/"experiments/assets/urdfs"
SIBLING = ROOT.parent/"DDT_Lab_EGG/ddt_ros2_control/urdfs"


def model_dir():
    if os.getenv("DDT_MODEL_DIR"):
        return Path(os.environ["DDT_MODEL_DIR"]).expanduser().resolve()
    return SIBLING if (SIBLING/URDF).is_file() else LOCAL


def verify(base):
    for name, digest in FILES.items():
        path = base/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"EGG 文件缺失或版本错误 {path}，检查 DDT_MODEL_DIR 或导入资源包")


def transfer(src=None, dest=None):
    if src:
        with zipfile.ZipFile(src) as archive:
            data = {name: archive.read(name) for name in FILES}
        if any(hashlib.sha256(data[k]).hexdigest() != v for k,v in FILES.items()):
            raise ValueError("资源包散列错误")
        for name, content in data.items():
            path = LOCAL/name
            if path.exists() and path.read_bytes() != content:
                raise ValueError(f"拒绝覆盖不同的文件 {path}")
        for name, content in data.items():
            path = LOCAL/name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(content)
        verify(LOCAL)
    if dest:
        verify(model_dir())
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED) as archive:
            for name in FILES:
                archive.write(model_dir()/name,name)
