"""J94-v2 development selection only. Never open final groups."""
import json
from pathlib import Path
import time

from methods.j94.evaluate import (
    eval_policy_group, export_candidate_inference, quick_sort_key,
    select_for_seed, select_main_weight, selection_dev_metrics,
)

ROOT = Path('experiments/J94-v2b')


def assess(path, group):
    assert group in ('quick_dev', 'sel_clean', 'sel_physics', 'sel_sensors')
    dest = path.parent / group
    if (dest / 'traces.npz').exists() and (dest / 'complete').exists():
        return json.loads((dest / 'summary.json').read_text())
    summary = eval_policy_group(path, group, workers=1 if group == 'sel_clean' else 8,
                                out_dir=dest)[0]
    (dest / 'complete').touch()
    return summary


def select(run):
    candidates = []
    for update in range(250, 3001, 250):
        ck = run / 'candidates' / f'cand_{update:04d}.pt'
        inf = run / 'dev' / ck.stem / 'policy.pt'
        inf.parent.mkdir(exist_ok=True, parents=True)
        digest = export_candidate_inference(ck, inf)
        quick = assess(inf, 'quick_dev')
        candidates.append(dict(update=update, quick=quick, inf_path=str(inf),
                               candidate_path=str(ck), sha256=digest))
    top = sorted(candidates, key=lambda c: quick_sort_key(c['quick'], c['update']))[:3]
    for c in top:
        path = Path(c['inf_path'])
        c['nominal_summary'] = assess(path, 'sel_clean')
        c['sel_summary'] = [assess(path, g) for g in ('sel_physics', 'sel_sensors')]
        c['metrics'] = selection_dev_metrics(*c['sel_summary'], c['nominal_summary'])
    best, ranked = select_for_seed(candidates, top)
    best['seed'] = int(run.parent.name)
    (run / 'dev' / 'selection.json').write_text(json.dumps(dict(best=best, ranked=ranked), indent=2))
    return best


def main():
    for name, folder in [('full', 'J94-full'), ('R4', 'R4')]:
        summary = ROOT / '_schedulers' / f'{name}_seeds_summary.json'
        while not summary.exists():
            time.sleep(30)
        results = json.loads(summary.read_text())['results']
        winners = []
        for seed in (42, 43, 44):
            run = ROOT / folder / str(seed) / 'run1'
            if not results.get(str(seed), {}).get('ok'):
                print('failed training', folder, seed, flush=True)
                continue
            assert json.loads((run / 'train_summary.json').read_text())['updates'] == 3000
            best = select(run)
            print(folder, seed, best['update'], best['metrics'], flush=True)
            winners.append(best)
        main_weight = select_main_weight(winners)[0] if len(winners) == 3 else None
        if main_weight and main_weight['development_failed']:
            main_weight = None
        (ROOT / folder / 'development.json').write_text(json.dumps(
            dict(training=results, best_by_seed=winners, main_weight=main_weight), indent=2))


if __name__ == '__main__':
    main()
