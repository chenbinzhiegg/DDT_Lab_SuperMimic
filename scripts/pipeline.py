"""跨设备训练与评估。评估分支只加载现有模型。"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from check_env import CFG, FILES, ROOT, check


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["train","eval"])
    p.add_argument("--out",type=Path)
    p.add_argument("--seed",type=int,default=CFG["seeds"][0])
    p.add_argument("--legs",type=Path)
    p.add_argument("--rough",type=Path)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    training = a.mode=="train"
    if training and (a.legs or a.rough):
        p.error("train 不接受评估权重")
    versions = check()
    out = (a.out or ROOT/"experiments"/f"{a.mode}-{time.time_ns()}").resolve()
    latest = ROOT/"experiments/latest-training.txt"
    if not training:
        if not a.legs and not a.rough and latest.exists():
            run = ROOT/latest.read_text().strip()
            a.legs, a.rough = run/"legs/round1.pt", run/"rough/round1.pt"
        if not a.legs or not a.rough or not all(x.is_file() for x in (a.legs,a.rough)):
            p.error("需要已完成的一键训练或同时传入 --legs 和 --rough")
    if not a.dry_run:
        out.mkdir(parents=True,exist_ok=False)
        meta = dict(config=CFG,assets=FILES,versions=versions,mode=a.mode,
                    seed=a.seed if training else None)
        (out/"run.json").write_text(json.dumps(meta,indent=2))

    def run_module(name, *args):
        cmd = [sys.executable,"-m","supermimic."+name,*map(str,args)]
        print(*cmd,flush=True)
        if not a.dry_run:
            subprocess.run(cmd,cwd=ROOT,check=True)

    if training:
        for task in ("high","double","duck"):
            folder = out/"demos"/task
            run_module("challenge",task,"--out",folder)
            if not a.dry_run and not json.loads((folder/"result.json").read_text())["passed"]:
                sys.exit(f"{task} 示范未通过，停止训练")
        run_module("skills","--demos",out/"demos","--seed",a.seed,"--out",out/"legs")
        run_module("rough","--seed",a.seed,"--out",out/"rough")
    else:
        run_module("skills","--evaluate",a.legs.resolve(),"--out",out/"legs")
        run_module("rough","--resume",a.rough.resolve(),"--out",out/"rough")
    if a.dry_run:
        return
    folders = [out/"legs"/f"six-{t}" for t in ("high","double","duck")]
    folders.append(out/"rough"/f'learned-{round(CFG["heights"]["rough"]*1000)}')
    summary = {}
    for folder in folders:
        r = json.loads((folder/"result.json").read_text())
        summary[r["task"]] = {k:r[k] for k in ("height","passed","failures","peak_roll_deg","peak_y_m")}
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(out,summary)
    if training:
        latest.parent.mkdir(exist_ok=True)
        latest.write_text(str(out.relative_to(ROOT) if out.is_relative_to(ROOT) else out))
    if not all(r["passed"] for r in summary.values()):
        sys.exit("存在未通过场景，请检查 summary.json")


if __name__=="__main__":
    main()
