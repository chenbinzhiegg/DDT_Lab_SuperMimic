"""修正离线示范库 liftoff_step/touch_step 标签并在新目录重训世界模型、重跑留出验证。

不覆盖 experiments/J94-v1/dataset 与 experiments/J94-v1/prewarm 中的原始 v1 产物。
用法：python -m methods.j94.eventfix_prewarm
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from methods.j94.sim import _first_liftoff_ctrl, _first_touch_ctrl
from methods.j94.pretrain import build_fixed_replay_episode, compute_state_normalization, pretrain_wm, verify_wm_holdout
from methods.j94.world_model import WorldModel
from methods.j94.replay import ReplayBuffer


def run_eventfix_prewarm(src_dataset='experiments/J94-v1/dataset',
                         out_dataset='experiments/J94-v1/dataset_eventfix',
                         out_prewarm='experiments/J94-v1/prewarm_eventfix',
                         wm_steps=3000, wm_batch=384, seed=42):
    src_d, out_d, out_p = Path(src_dataset), Path(out_dataset), Path(out_prewarm)
    done_marker = out_p / 'wm_holdout_report.json'
    if done_marker.exists():
        raise RuntimeError(f'refusing to overwrite existing eventfix prewarm outputs: {done_marker}')
    (out_d / 'fixed').mkdir(parents=True, exist_ok=True)
    out_p.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_d / 'split.json', out_d / 'split.json')
    if (src_d / 'dataset_summary.json').exists():
        shutil.copy2(src_d / 'dataset_summary.json', out_d / 'dataset_summary_source_copy.json')

    # Only fixed-PD episodes feed WM windows and carry loads_sub; raw variable-gain npz are archive-only.
    fix_stats = {}
    for sub in ('fixed',):
        for p in sorted((src_d / sub).glob('*.npz')):
            loaded = np.load(p, allow_pickle=True)
            eps = loaded['eps'].tolist()
            changed, old_ls_all, new_ls_all, new_ts_all = 0, [], [], []
            for e in eps:
                ls_old, ts_old = e.get('liftoff_step'), e.get('touch_step')
                ls_new = _first_liftoff_ctrl(e['loads_sub'])
                ts_new = _first_touch_ctrl(e['loads_sub'])
                e['liftoff_step_old_buggy'] = ls_old
                e['touch_step_old_buggy'] = ts_old
                e['liftoff_step'] = ls_new
                e['touch_step'] = ts_new
                if ls_new != ls_old or ts_new != ts_old:
                    changed += 1
                if ls_old is not None:
                    old_ls_all.append(ls_old)
                if ls_new is not None:
                    new_ls_all.append(ls_new)
                if ts_new is not None:
                    new_ts_all.append(ts_new)
            out_npz = out_d / sub / p.name
            np.savez_compressed(out_npz, **{k: loaded[k] for k in loaded.files if k != 'eps'}, eps=np.array(eps, dtype=object))
            loaded.close()
            fix_stats[f'{sub}/{p.stem}'] = dict(
                n=len(eps), changed=changed,
                old_ls_median=float(np.median(old_ls_all)) if old_ls_all else None,
                new_ls_median=float(np.median(new_ls_all)) if new_ls_all else None,
                new_ls_range=[int(min(new_ls_all)), int(max(new_ls_all))] if new_ls_all else None,
                new_ts_median=float(np.median(new_ts_all)) if new_ts_all else None,
                new_ts_range=[int(min(new_ts_all)), int(max(new_ts_all))] if new_ts_all else None,
            )
            print('eventfix', sub, p.stem, fix_stats[f'{sub}/{p.stem}'], flush=True)

    (out_d / 'event_index_fix_report.json').write_text(json.dumps(fix_stats, indent=2))

    fix_dir = out_d / 'fixed'
    split = json.loads((out_d / 'split.json').read_text())
    train_rb = ReplayBuffer(capacity=10_000_000)
    for src in ('D43', 'Dfixed', 'C43', 'A3', 'B', 'walk'):
        eps = np.load(str(fix_dir / f'{src}.npz'), allow_pickle=True)['eps'].tolist()
        tr_set = set(split['train_indices'][src])
        for e in eps:
            if e['index'] in tr_set:
                train_rb.add_episode(build_fixed_replay_episode(e, src))
    mean, std, _ = compute_state_normalization([train_rb.episodes[eid] for eid in train_rb.order])
    wm = WorldModel(mean, std)
    t0 = time.time()
    wm_info = pretrain_wm(wm, train_rb, device='cuda', steps=wm_steps, batch=wm_batch, seed=seed, log_every=500)
    wm_info['retrained_after_event_index_fix'] = True
    wm_info['data_source'] = str(fix_dir)
    torch.save(dict(state_dict=wm.state_dict(), mean=mean, std=std, pretrain_info=wm_info), str(out_p / 'wm_pretrained.pt'))

    report = verify_wm_holdout(wm, str(fix_dir), str(out_d / 'split.json'), device='cuda')
    report['pretrain_info'] = wm_info
    (out_p / 'wm_holdout_report.json').write_text(json.dumps(report, indent=2))
    summary = dict(elapsed_s=time.time() - t0, bucket_counts=report['counts_per_bucket'],
                   gate=report['gate'], first_touchdown_time=report['first_touchdown_time'])
    print('EVENTFIX WM SUMMARY:', json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    run_eventfix_prewarm()
