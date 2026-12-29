"""Select on clean simulation, then report paired held-out trials with no retries."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from methods.j92 import Actor
from methods.landing import model, simulate
from supermimic.profile import verify, model_dir


def choose(folder):
    rows = [json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
    candidates = [x for x in rows if x.get('passed')]
    if not candidates:
        raise ValueError(f'{folder}: no clean pass')
    # Prefer no unloading, then low peak, tie break by earliest iteration.
    best = min(candidates,key=lambda x:(x['gap_ms'],x['peak_N'],x['it']))
    return folder/f"{best['it']}.pt"


def evaluate(checkpoint,out,count=32,seed=29200,sensors=False):
    torch.set_num_threads(1)
    verify(model_dir())
    saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
    stage = saved['stage']
    soft = saved.get('soft',False)
    blend = saved.get('blend',False)
    actor = Actor(stage=='C',saved.get('steer',False))
    actor.load_state_dict(saved['actor'])
    m = model(True)
    out.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(seed)
    cases = list(zip(rng.uniform(.9,1.1,count),rng.uniform(-.06,.06,count)))
    if sensors:
        cases = [(1.,0.)]*count
    report = dict(sensors=sensors,stage=stage,seed=seed,count=count,train_seed=saved['seed'],it=saved['it'])
    for name,policy in [('base',None),('matched',None),('policy',actor)]:
        compliant = soft and name!="base"
        clean,q,trace = simulate(m,stage,policy,soft=compliant,blend=blend)
        np.save(out/f'{name}.npy',q)
        np.save(out/f'{name}-trace.npy',trace)
        rows = [dict(mu=mu,kick=kick,**simulate(m,stage,policy,mu,kick,soft=compliant,blend=blend,
                     sensor=np.random.default_rng([seed,i]) if sensors else None)[0])
                for i,(mu,kick) in enumerate(cases)]
        (out/f'{name}.json').write_text(json.dumps(rows,indent=2))
        peaks = [x['peak_N'] for x in rows if 'peak_N' in x]
        report[name] = dict(clean=clean,passed=sum(x['passed'] for x in rows),
                            landing=sum(x.get('landing',False) for x in rows),
                            retap=sum(x.get('gap_ms',0)>=40 for x in rows),
                            peak_p95=float(np.percentile(peaks,95)) if peaks else None)
    report['advance'] = bool(report['policy']['clean']['passed'] and
                             report['policy']['passed']>=.9*count and not report['policy']['retap'])
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--count',type=int,default=32)
    parser.add_argument('--seed',type=int,default=29200)
    parser.add_argument('--sensors',action='store_true')
    a = parser.parse_args()
    evaluate(choose(a.source) if a.source.is_dir() else a.source,a.out,a.count,a.seed,a.sensors)
