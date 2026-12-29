"""J94 只读评测、基线对照（R0–R3）、开发选模、冻结指纹与配对 bootstrap 统计。

CPU MuJoCo 评测：worker 内单线程推理，不占用训练 GPU。
"""
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from methods.j94.config import load_design
from methods.j94.policy import load_task_inference
from methods.j94.observation import compute_action_bounds
from methods.j94.sim import build_fixed_model, build_variable_model, InputManifest, run_j94_episode, run_j93_legacy
from methods.j94.scoring import score_j92_compat, t1_liftoff_info

# ---------------------------------------------------------------------------
# Group specifications per preregistration §6.2 (configs/j94-design.json)
# ---------------------------------------------------------------------------

GROUP_SPECS = {
    'sel_clean': dict(seed=94122, count=1, condition='clean'),
    'clean': dict(seed=94200, count=1, condition='clean'),
    'physics': dict(seed=94201, count=256, condition='physics'),
    'sensors_1': dict(seed=94202, count=256, condition='sensors'),
    'sensors_2': dict(seed=94203, count=256, condition='sensors'),
    'combined': dict(seed=94204, count=256, condition='combined'),
    'quick_dev': dict(seed=94121, count=32, condition='sensors'),
    'sel_physics': dict(seed=94122, count=64, condition='physics'),
    'sel_sensors': dict(seed=94122, count=64, condition='sensors'),
}


def wilson(k, n, z=1.959963984540054):
    if n <= 0:
        return [None, None]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / denom
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def make_manifest(group_name, go_ms=520.0, target_deg=90.0, speed_mps=0.5):
    spec = GROUP_SPECS[group_name]
    return InputManifest(f'j94_eval_{group_name}', spec['seed'], spec['count'],
                         condition=spec['condition'], nominal_go_ms=go_ms,
                         target_deg=target_deg, speed_mps=speed_mps)


# ---------------------------------------------------------------------------
# Worker pool for policy evaluation (fork-safe, CPU only)
# ---------------------------------------------------------------------------

_E_MODEL = None
_E_INF = None
_E_AC = None
_E_AH = None


def _eval_init(inf_path, fixed_intent=False):
    global _E_MODEL, _E_INF, _E_AC, _E_AH
    torch.set_num_threads(1)
    _E_MODEL = build_fixed_model()
    _E_INF, _ = load_task_inference(inf_path, map_location='cpu')
    _E_INF.eval()
    _E_AC, _E_AH, _, _ = compute_action_bounds(_E_MODEL)


def _eval_one(task):
    group_name, i, fixed_intent = task
    mf = make_manifest(group_name)
    return _eval_one_with_manifest((group_name, i, fixed_intent, mf, None))


def _eval_one_with_manifest(args):
    group_name, i, fixed_intent, mf, hook = args
    o = run_j94_episode(
        _E_MODEL, _E_INF, _E_AC, _E_AH, mf, i,
        target_deg=90.0, speed_mps=0.5, fixed_intent=fixed_intent,
        compute_reward=False, terminate_on_fall=False,
        perturb_hook=hook,
    )
    st, j92, ex = o['strict'], o['j92'], o['extra']
    rec = episode_record(st, j92, ex, i)
    trace = o['trace']
    u_exec = ex['u_exec']
    return rec, dict(
        trace=trace.astype(np.float32), u_exec=u_exec.astype(np.float32),
        ctrl_target=ex['ctrl_target'].astype(np.float32), ctrl_sent=ex['ctrl_sent'].astype(np.float32),
        w_diff_target=np.asarray(ex['w_diff_target'], dtype=np.float32),
        w_diff_sent=np.asarray(ex['w_diff_sent'], dtype=np.float32),
        calf_target=np.asarray(ex['calf_target'], dtype=np.float32),
        calf_sent=np.asarray(ex['calf_sent'], dtype=np.float32),
        yaw_est=np.asarray(ex['yaw_est_list'], dtype=np.float32),
        go_enter=np.asarray(ex['go_enter_list'], dtype=np.float32),
        pos_arr=ex['poses'][:ex['steps_run']].astype(np.float32),
        u_target_wheel_diff_raw=(ex['w_diff_target']),
    )


def episode_record(st, j92, ex, idx):
    reasons = list(st.get('fail_reasons', []))
    biref_iv = int(st.get('bilateral_reflow_intervals', 0))
    biref_ms = float(st.get('bilateral_reflow_ms', 0.0))
    gap_ms = st.get('gap_ms', None)
    gap_timeout = bool(any(r == 'single_wheel_gap_ge_40ms' for r in reasons) or (gap_ms is not None and np.isfinite(gap_ms) and gap_ms >= 40.0))
    biref = bool(biref_iv > 0 or biref_ms > 0.0 or 'bilateral_reflow_after_touchdown' in reasons)
    peak = st.get('peak_N', None)
    return dict(
        index=int(idx), strict_pass=bool(st.get('passed', False)), j92_pass=bool(j92.get('passed', False)),
        landing=bool(st.get('landing', False)), strict_landing=bool(st.get('landing', False)),
        biref=biref, biref_iv=biref_iv, biref_ms=biref_ms,
        gap_timeout=gap_timeout, gap_ms=(float(gap_ms) if gap_ms is not None and np.isfinite(gap_ms) else None),
        fall=bool(st.get('fall', False)), early_reset=bool(st.get('early_reset', False)),
        finite=bool(st.get('finite', True)), missing=bool(st.get('missing', False)),
        peak_N=(float(peak) if peak is not None and np.isfinite(peak) else None),
        flight_ms=float(st.get('flight_ms', 0.0) or 0.0),
        air_deg=float(st['air_deg']) if st.get('air_deg') is not None and np.isfinite(st['air_deg']) else None,
        final_deg=float(st['final_deg']) if st.get('final_deg') is not None and np.isfinite(st['final_deg']) else None,
        flex_deg=float(st['flex_deg']) if st.get('flex_deg') is not None and np.isfinite(st['flex_deg']) else None,
        pre_deg=float(st['pre_deg']) if st.get('pre_deg') is not None and np.isfinite(st['pre_deg']) else None,
        post_deg=float(st['post_deg']) if st.get('post_deg') is not None and np.isfinite(st['post_deg']) else None,
        pre_speed_mps=float(st['pre_speed_mps']) if st.get('pre_speed_mps') is not None and np.isfinite(st.get('pre_speed_mps', np.nan)) else None,
        z_min_m=float(st['z_min_m']) if st.get('z_min_m') is not None and np.isfinite(st.get('z_min_m', np.nan)) else None,
        up_min=float(st['up_min']) if st.get('up_min') is not None and np.isfinite(st.get('up_min', np.nan)) else None,
        nonwheel_max_N=float(ex.get('nonwheel_max_N', st.get('nonwheel_max_N', 0.0)) or 0.0),
        joint_oob_max_rad=float(ex.get('joint_oob_max_rad', 0.0) or 0.0),
        leg_sat_rate=float(ex.get('leg_sat_rate', 0.0) or 0.0), wheel_sat_rate=float(ex.get('wheel_sat_rate', 0.0) or 0.0),
        fail_reasons=reasons, steps_run=int(ex.get('steps_run', 150)),
    )


def summarize_records(records, delays=None):
    n = len(records)
    k_strict = sum(r['strict_pass'] for r in records)
    k_j92 = sum(r['j92_pass'] for r in records)
    k_land = sum(r['strict_landing'] for r in records)
    peaks = [r['peak_N'] for r in records if r['peak_N'] is not None and np.isfinite(r['peak_N'])]
    reason_counts = {}
    for r in records:
        for rs in r['fail_reasons']:
            reason_counts[rs] = reason_counts.get(rs, 0) + 1
    summary = dict(
        n=n, strict_pass=k_strict, strict_rate=(k_strict / n if n else 0.0), strict_wilson95=wilson(k_strict, n),
        j92_pass=k_j92, j92_rate=(k_j92 / n if n else 0.0), j92_wilson95=wilson(k_j92, n),
        strict_landing=k_land, strict_landing_rate=(k_land / n if n else 0.0),
        biref_count=sum(1 for r in records if r['biref']),
        gap_timeout_count=sum(1 for r in records if r['gap_timeout']),
        fall_count=sum(1 for r in records if r['fall']),
        early_reset_count=sum(1 for r in records if r['early_reset']),
        nonfinite_count=sum(1 for r in records if not r['finite']),
        missing_count=sum(1 for r in records if r['missing']),
        peak_max_N=(max(peaks) if peaks else None), peak_p50_N=(float(np.percentile(peaks, 50)) if peaks else None),
        peak_p95_N=(float(np.percentile(peaks, 95)) if peaks else None),
        nonwheel_max_N=max((r['nonwheel_max_N'] for r in records), default=0.0),
        joint_oob_max_rad=max((r['joint_oob_max_rad'] for r in records), default=0.0),
        fail_reason_counts=dict(sorted(reason_counts.items(), key=lambda kv: -kv[1])),
    )
    if delays is not None:
        summary['by_delay'] = {}
        for d in (0, 1, 2, 3):
            sub = [r for r, dl in zip(records, delays) if int(dl) == int(d)]
            summary['by_delay'][str(d)] = dict(n=len(sub), strict_pass=sum(r['strict_pass'] for r in sub),
                                               biref=sum(1 for r in sub if r['biref']),
                                               strict_landing=sum(1 for r in sub if r['strict_landing']))
    return summary


def eval_policy_group(inf_path, group_name, workers=12, fixed_intent=False, out_dir=None):
    mf = make_manifest(group_name)
    count = GROUP_SPECS[group_name]['count']
    tasks = [(group_name, i, fixed_intent) for i in range(count)]
    ctx = mp.get_context('fork')
    with ctx.Pool(workers, initializer=_eval_init, initargs=(inf_path, fixed_intent)) as pool:
        results = pool.map(_eval_one, tasks, chunksize=max(1, count // (workers * 4)))
    recs = [r[0] for r in results]
    delays = mf.delay.tolist() if group_name == 'combined' else None
    summary = summarize_records(recs, delays=delays)
    summary.update(group=group_name, seed=GROUP_SPECS[group_name]['seed'], fixed_intent=bool(fixed_intent),
                   manifest_sha256=hashlib.sha256(json.dumps(mf.to_dict(), sort_keys=True).encode()).hexdigest(),
                   truth_used=False, manual_timing=False, controller='J94 TaskInference (fixed PD)')
    if out_dir is not None:
        save_eval_artifacts(out_dir, recs, summary, results, mf)
    return summary, recs, results, mf


def save_eval_artifacts(out_dir, recs, summary, results, mf):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    (out / 'episodes.json').write_text(json.dumps(recs, indent=2))
    (out / 'manifest.json').write_text(json.dumps(mf.to_dict(), indent=2))
    # Save compact per-episode arrays needed for replay/curves/ablation
    pack = dict(trace=np.stack([r[1]['trace'] for r in results]).astype(np.float32),
                ctrl_target=np.stack([r[1]['ctrl_target'] for r in results]).astype(np.float32),
                ctrl_sent=np.stack([r[1]['ctrl_sent'] for r in results]).astype(np.float32),
                w_diff_target=np.stack([r[1]['w_diff_target'] for r in results]).astype(np.float32),
                w_diff_sent=np.stack([r[1]['w_diff_sent'] for r in results]).astype(np.float32),
                calf_target=np.stack([r[1]['calf_target'] for r in results]).astype(np.float32),
                calf_sent=np.stack([r[1]['calf_sent'] for r in results]).astype(np.float32),
                go_enter=np.stack([r[1]['go_enter'] for r in results]).astype(np.float32),
                pos_arr=np.stack([r[1]['pos_arr'] for r in results]).astype(np.float32))
    np.savez_compressed(out / 'traces.npz', **pack)


# ---------------------------------------------------------------------------
# Baselines R0, R1 (three weight variants; 43 primary), R2, R3
# ---------------------------------------------------------------------------

_B_MODEL = None
_B_LEGACY = None


def _base_init(spec_name):
    global _B_MODEL, _B_LEGACY
    torch.set_num_threads(1)
    from methods.j93 import Driver, Launch, landing
    _B_MODEL = build_variable_model()
    L_landing = landing('experiments/J92C-44/95.pt')
    cache = {}
    if spec_name in ('R0', 'Dfixed'):
        drv = Driver(None, reference=None, brake=True, boost=True)
        _B_LEGACY = ('Dfixed', L_landing, drv)
    elif spec_name.startswith('R1') or spec_name in ('D42', 'D43', 'D44'):
        mp_name = {'R1': 'J93-43', 'R1_42': 'J93-42', 'R1_43': 'J93-43', 'R1_44': 'J93-44',
                   'D42': 'J93-42', 'D43': 'J93-43', 'D44': 'J93-44'}[spec_name]
        path = {'J93-42': 'experiments/J93-42/30.pt', 'J93-43': 'experiments/J93-43/120.pt', 'J93-44': 'experiments/J93-44/90.pt'}[mp_name]
        saved = torch.load(path, map_location='cpu', weights_only=True)
        la = Launch(saved['actor']['ref'])
        la.load_state_dict(saved['actor'])
        la.eval()
        drv = Driver(la, reference=la.ref.numpy(), brake=True, boost=True)
        _B_LEGACY = (spec_name, L_landing, drv)
    elif spec_name in ('R2', 'C43'):
        saved = torch.load('experiments/J93-43/120.pt', map_location='cpu', weights_only=True)
        la = Launch(saved['actor']['ref'])
        la.load_state_dict(saved['actor'])
        la.eval()
        drv = Driver(la, reference=None, brake=True, boost=False)
        _B_LEGACY = ('C43', L_landing, drv)
    else:
        raise ValueError(spec_name)


def _base_one(task):
    group_name, i = task
    mf = make_manifest(group_name)
    _, frozen, drv = _B_LEGACY
    noise_on = mf.has_noise(i)
    out = run_j93_legacy(_B_MODEL, frozen, driver=drv, stage='C',
                         mu=float(mf.mu[i]), kick=float(mf.kick_z[i]),
                         sensor_u=(mf.j93_sensor_u[i] if noise_on else None),
                         soft=True, blend=True, stop_on_fall=False, truth_used=True)
    st, j92, ex = out['strict'], out['j92'], out['extra']
    rec = episode_record(st, j92, ex, i)
    # run_j93_legacy pads trace to 1500 rows for strict; record missing / early_reset cleanly
    if ex['early_reset'] or ex['nonfinite']:
        rec['early_reset'] = True
        rec['strict_pass'] = False
        if 'early_reset' not in rec['fail_reasons']:
            rec['fail_reasons'].append('early_reset')
    return rec, out['trace'].astype(np.float32), ex


def eval_baseline_group(baseline_id, group_name, workers=12, out_dir=None):
    mf = make_manifest(group_name)
    count = GROUP_SPECS[group_name]['count']
    ctx = mp.get_context('fork')
    with ctx.Pool(workers, initializer=_base_init, initargs=(baseline_id,)) as pool:
        results = pool.map(_base_one, [(group_name, i) for i in range(count)], chunksize=max(1, count // (workers * 4)))
    recs = [r[0] for r in results]
    summary = summarize_records(recs)
    summary.update(group=group_name, seed=GROUP_SPECS[group_name]['seed'], fixed_intent=True,
                   manifest_sha256=hashlib.sha256(json.dumps(mf.to_dict(), sort_keys=True).encode()).hexdigest(),
                   truth_used=True, manual_timing=True, controller=f'Legacy variable-gain baseline {baseline_id}')
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))
        (out / 'episodes.json').write_text(json.dumps(recs, indent=2))
        (out / 'manifest.json').write_text(json.dumps(mf.to_dict(), indent=2))
        np.savez_compressed(out / 'traces.npz', trace=np.stack([r[1] for r in results]).astype(np.float32),
                            u_phys=np.stack([r[2]['u_phys'] for r in results]).astype(np.float32))
    return summary, recs, results, mf


# ---------------------------------------------------------------------------
# Candidate inference export and selection (§6.3)
# ---------------------------------------------------------------------------

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def export_candidate_inference(cand_path, out_path):
    from methods.j94.policy import J94Policy, export_task_inference
    ck = torch.load(cand_path, map_location='cpu', weights_only=False)
    pol = J94Policy()
    pol.load_state_dict(ck['policy_sd'])
    inf = export_task_inference(pol, ck['action_center'], ck['action_half'], out_path)
    return sha256_file(out_path)


def quick_sort_key(summary, update):
    return (int(summary['biref_count']), int(summary['gap_timeout_count']),
            -int(summary['strict_pass']), float(summary['peak_p95_N']) if summary['peak_p95_N'] is not None else 1e9,
            int(update))


def selection_dev_metrics(dev_physics, dev_sensors, clean_rec_summary):
    s_p = dev_physics
    s_s = dev_sensors
    nominal_pass = bool(clean_rec_summary['strict_pass'])
    clean_gate = bool(s_p['biref_count'] == 0 and s_p['gap_timeout_count'] == 0 and s_p['fall_count'] == 0
                      and s_s['biref_count'] == 0 and s_s['gap_timeout_count'] == 0 and s_s['fall_count'] == 0)
    min_rate = min(s_p['strict_rate'], s_s['strict_rate'])
    peaks = [s_p['peak_p95_N'], s_s['peak_p95_N']]
    peaks = [p for p in peaks if p is not None]
    p95 = float(max(peaks)) if peaks else 1e9
    qualified = bool(nominal_pass and clean_gate)
    # Same ordering rule used both to pick the best qualified and to record the closest fallback if none qualified
    return dict(nominal_pass=nominal_pass, clean_gate=clean_gate, qualified=qualified,
                min_strict_rate=min_rate, peak_p95_max=p95,
                sort_key=(0 if qualified else 1, -min_rate, p95))


def select_for_seed(candidates_with_summaries, top3_sel_results):
    """top3_sel_results: list of dict(candidate_path, update, sel_summary, nominal_summary, metrics)."""
    sel_sorted = sorted(top3_sel_results, key=lambda r: (r['metrics']['sort_key'], r['update']))
    best = sel_sorted[0]
    dev_failed = not best['metrics']['qualified']
    best = dict(best)
    best['development_failed'] = dev_failed
    best['diagnostic_only_if_failed'] = dev_failed
    return best, sel_sorted


def select_main_weight(seed_best_list):
    """seed_best_list: list of dict(seed, candidate_path, update, inf_path, metrics, development_failed).
    Same development rule across seeds; ties prefer smaller seed."""
    ranked = sorted(seed_best_list, key=lambda r: (r['metrics']['sort_key'], r['development_failed'], int(r['seed'])))
    return ranked[0], ranked


def paired_bootstrap_noisy(full_recs_s1, full_recs_s2, r0_recs_s1, r0_recs_s2, n_boot=10000, seed=94207):
    """Preregistration §6.3.4: full - R0 strict full-jump rate difference, equal-weight sensors_1 & sensors_2,
    paired resampling within each group (shared indices per group), 10000 draws with seed 94207."""
    rng = np.random.default_rng(seed)
    f1 = np.array([r['strict_pass'] for r in full_recs_s1], dtype=np.float64)
    f2 = np.array([r['strict_pass'] for r in full_recs_s2], dtype=np.float64)
    b1 = np.array([r['strict_pass'] for r in r0_recs_s1], dtype=np.float64)
    b2 = np.array([r['strict_pass'] for r in r0_recs_s2], dtype=np.float64)
    n1, n2 = len(f1), len(f2)
    point_d = 0.5 * (f1.mean() - b1.mean()) + 0.5 * (f2.mean() - b2.mean())
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        i1 = rng.integers(0, n1, size=n1)
        i2 = rng.integers(0, n2, size=n2)
        diffs[i] = 0.5 * ((f1[i1] - b1[i1]).mean()) + 0.5 * ((f2[i2] - b2[i2]).mean())
    new_success_s1 = int(np.sum((f1 > 0.5) & (b1 <= 0.5)))
    lost_success_s1 = int(np.sum((f1 <= 0.5) & (b1 > 0.5)))
    new_success_s2 = int(np.sum((f2 > 0.5) & (b2 <= 0.5)))
    lost_success_s2 = int(np.sum((f2 <= 0.5) & (b2 > 0.5)))
    return dict(
        point_diff=float(point_d), diff_ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        n_boot=int(n_boot), seed=int(seed),
        sensors_1_diff=float(f1.mean() - b1.mean()), sensors_2_diff=float(f2.mean() - b2.mean()),
        new_success_sensors_1=new_success_s1, lost_success_sensors_1=lost_success_s1,
        new_success_sensors_2=new_success_s2, lost_success_sensors_2=lost_success_s2,
        supports_superiority_R0=bool(np.percentile(diffs, 2.5) > 0.0),
        supports_noninferiority_5pp=bool(np.percentile(diffs, 2.5) >= -0.05),
    )
