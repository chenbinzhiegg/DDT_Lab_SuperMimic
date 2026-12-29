"""Template-compatible entry points for D1H J90."""
import argparse
import hashlib
import json
from pathlib import Path

from supermimic.profile import ROOT, model_dir, verify


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command',choices=['check','plan','smoke','train'])
    p.add_argument('--stationary',action='store_true')
    p.add_argument('--seed',type=int)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    cfg = json.loads((ROOT/'experiment.json').read_text())
    if args.stationary:
        cfg.pop('forward',None)
    if args.seed is not None:
        cfg['seed'] = args.seed
    if args.command == 'smoke':
        cfg.update(iterations=2,envs=2,eval_count=2,batch=16,save_every=2)
    if [cfg[k] for k in ('robot','terrain','method','task')] != ['d1h','flat','supermimic','jump90']:
        p.error('Only D1H flat SuperMimic jump90 is implemented')
    digest = hashlib.sha256(json.dumps(cfg,sort_keys=True).encode())
    for file in ['methods/jump90.py','configs/d1h.json','configs/egg-assets.json',
                 'supermimic/mj.py','supermimic/core.py']:
        digest.update((ROOT/file).read_bytes())
    key = digest.hexdigest()[:12]
    print(key,cfg,flush=True)
    if args.command == 'plan':
        return
    verify(model_dir())
    from methods.jump90 import train, reference, model
    if args.command == 'check':
        forward = cfg.get("forward",False)
        print(reference(model(forward),forward)[2])
        return
    out = args.out or ROOT/'experiments'/key
    out.mkdir(parents=True,exist_ok=False)
    (out/'plan.json').write_text(json.dumps(dict(plan=key,**cfg),indent=2))
    train(cfg,out)


if __name__ == '__main__':
    main()
