"""Paired, held-out MuJoCo evaluation. Does not use Isaac benchmark seeds."""
import argparse
import json
from pathlib import Path

import torch

from methods.jump90 import Policy, evaluate, model, reference
from supermimic.profile import model_dir, verify


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=29100)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    verify(model_dir())
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    cfg = dict(saved["cfg"], eval_seed=args.seed, eval_count=args.count)
    if not cfg.get("forward"):
        p.error("Expected a J91 forward checkpoint")
    actor = Policy()
    actor.load_state_dict(saved["actor"])
    m = model(True)
    ref, goals, _ = reference(m,True)
    torch.testing.assert_close(ref,saved["ref"])
    out = args.out or args.checkpoint.with_suffix("").with_name(f"{args.checkpoint.stem}-eval-{args.seed}")
    out.mkdir(exist_ok=False)
    report = dict(seed=args.seed,count=args.count)
    for name, policy in [("baseline",None), ("learned",actor)]:
        report[name] = evaluate(m,policy,goals,cfg,out,name)
    print(report)
    (out/"summary.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
