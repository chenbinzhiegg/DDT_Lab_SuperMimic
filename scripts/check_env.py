"""只检查环境、模型及路径，不运行训练。"""
import argparse
import importlib.metadata as metadata
import importlib.util
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supermimic.profile import CFG, FILES, ROOT, model_dir, transfer, verify


def check(isaac=False):
    verify(model_dir())
    print("EGG", model_dir(), len(FILES), "个文件校验通过")
    versions = dict(system=platform.system(), python=platform.python_version())
    for name in ("mujoco","torch","numpy","matplotlib","Pillow"):
        versions[name] = metadata.version(name)
    print(versions)
    if versions["mujoco"] != CFG["mujoco"]:
        raise ValueError("请在独立环境使用 mujoco==" + CFG["mujoco"])
    if (CFG["dt"],CFG["control_dt"]) != (.002,.02):
        raise ValueError("当前轨迹需要 2 ms 物理步、20 ms 控制步")
    import torch
    from supermimic.mj import build
    from supermimic.protocol import load_reference
    m = build(egg=True)
    if m.nu != 8 or m.opt.timestep != CFG["dt"]:
        raise ValueError("模型维度或步长错误")
    for path in ("s","spin","eight"):
        load_reference(ROOT/f"docs/references/d1h_{path}_reference.csv")
    if isaac:
        for name in ("isaaclab","isaacsim"):
            versions[name] = metadata.version(name)
        spec = importlib.util.find_spec("ddt_lab")
        if not spec or not Path(spec.origin).resolve().is_relative_to(ROOT/"source/ddt_lab"):
            raise ValueError("ddt_lab 来源错误，请先 source scripts/setup_env.sh")
        versions["gpu"] = torch.cuda.get_device_name(0)
        print(spec.origin, versions)
    return versions


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--isaac",action="store_true")
    p.add_argument("--export-assets",type=Path)
    p.add_argument("--import-assets",type=Path)
    a = p.parse_args()
    try:
        transfer(a.import_assets,a.export_assets)
        check(a.isaac)
    except Exception as e:
        sys.exit(f"检查未通过：{e}。参见 docs/Mac实验指南.md")
    print("环境检查通过")
