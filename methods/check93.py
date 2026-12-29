"""J93 paired evaluation. Select checkpoints on nominal conditions only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from methods.j93 import Actor, Driver, Launch, model, simulate
from supermimic.profile import model_dir, verify


def choose(folder):
    rows = [json.loads(s) for s in (folder/'metrics.jsonl').read_text().splitlines()]
    valid = [r for r in rows if r.get('passed') and r['it']>10]
    if not valid:
        raise ValueError(f'No learned clean pass in {folder}')
    best = min(valid,key=lambda r:(abs(r['air_deg']-90)+abs(r['heading']-90),r['it']))
    return folder/f"{best['it']}.pt"


def restore(path):
    data = torch.load(path,map_location='cpu',weights_only=True)
    frozen = Actor(True)
    frozen.load_state_dict(data['landing'])
    actor = Launch(data['actor']['ref'])
    actor.load_state_dict(data['actor'])
    return frozen.eval(),actor.eval()


def run(source,out,variant,count,seed,anchor=False,brake=False,boost=False):
    torch.set_num_threads(1)
    verify(model_dir())
    path = choose(source) if source.is_dir() else source
    frozen,actor = restore(path)
    m = model(True)
    out.mkdir(parents=True,exist_ok=False)
    reference = actor.ref.numpy() if anchor else None
    def trial(mu=1.,kick=0.,sensor=None):
        driver = None if variant=='j92' else Driver(actor if variant=='learned' else None,reference=reference,brake=brake,boost=boost)
        return simulate(m,'C',frozen,mu,kick,soft=True,blend=True,sensor=sensor,launch=driver)
    clean,poses,trace = trial()
    np.save(out/'poses.npy',poses)
    np.save(out/'trace.npy',trace)
    result = dict(boost=boost,brake=brake,anchor=anchor,checkpoint=str(path),variant=variant,count=count,seed=seed,clean=clean)
    rng = np.random.default_rng(seed)
    cases = list(zip(rng.uniform(.9,1.1,count),rng.uniform(-.06,.06,count)))
    for group in ('physics','sensors'):
        rows = []
        for i,(mu,kick) in enumerate(cases):
            if group=='physics':
                score = trial(mu,kick)[0]
            else:
                score = trial(sensor=np.random.default_rng([seed,i]))[0]
            rows.append(score)
        (out/f'{group}.json').write_text(json.dumps(rows,indent=2))
        measured = [r for r in rows if not r.get('missing')]
        result[group] = dict(passed=sum(r['passed'] for r in rows),
                             landing=sum(r['landing'] for r in measured),
                             retap=sum(r['gap_ms']>=40 for r in measured),
                             air_fail=sum(abs(r['air_deg']-90)>5 for r in measured),
                             heading_fail=sum(abs(r['heading']-90)>5 for r in measured),
                             pre_fail=sum(r['pre']>10 for r in measured),
                             post_fail=sum(r['post']>10 for r in measured),
                             missing=count-len(measured),
                             peak_p95=float(np.percentile([r['peak_N'] for r in measured],95))
                             if measured else None)
        print(group,result[group],flush=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--variant',choices=['learned','fixed','j92'],default='learned')
    p.add_argument('--count',type=int,default=64)
    p.add_argument('--seed',type=int,default=39300)
    p.add_argument('--anchor',action='store_true')
    p.add_argument('--brake',action='store_true')
    p.add_argument('--boost',action='store_true',help='J93-D: 17 rad/s brake and 1 rad/s extra launch differential')
    run(**vars(p.parse_args()))
