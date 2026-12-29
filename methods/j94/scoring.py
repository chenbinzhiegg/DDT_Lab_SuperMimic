import numpy as np
import methods.landing as legacy

# 13 columns per physics interval k covering [k*dt, (k+1)*dt):
# 0 left_N, 1 right_N, 2 z_m, 3 vz_mps, 4 yaw_rad, 5 up, 6 knee_calf_mean_rad, 7 leg_dq_max_rads,
# 8 forward_speed_mps (along initial heading), 9 nonwheel_peak_N, 10 roll_deg, 11 pitch_deg, 12 wheel_dq_max_rads
TRACE_COLS = 13


def wilson(k, n, z=1.959963984540054):
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def summarize_episodes(rows, key='strict_pass'):
    rows = list(rows)
    n = len(rows)
    k = sum(1 for r in rows if r.get(key, False))
    out = {'n': n, 'pass': k, 'pass_rate': k / n if n else 0.0, 'wilson95': wilson(k, n)}
    if n:
        fails = [r for r in rows if not r.get(key, False)]
        out['pass_rate_wilson_pct'] = [100 * v for v in out['wilson95']]
        for field in ('fall', 'early_reset', 'missing'):
            if field in rows[0]:
                out[field + '_count'] = int(sum(1 for r in rows if r.get(field, False)))
        out['nonfinite_count'] = int(sum(1 for r in rows if not r.get('finite', True)))
        for metric in ('peak_N', 'air_deg', 'final_deg', 'flex_deg', 'flight_ms', 'gap_ms', 'bilateral_reflow_ms',
                       'nonwheel_max_N', 'leg_speed_max', 'yaw_est_error_deg'):
            vals = [float(r[metric]) for r in rows if metric in r and r[metric] is not None and np.isfinite(r[metric])]
            if vals:
                arr = np.asarray(vals)
                out[metric + '_mean'] = float(arr.mean())
                out[metric + '_std'] = float(arr.std())
                out[metric + '_p95'] = float(np.percentile(arr, 95))
        # failure cause counts (a failure can have multiple causes)
        causes = Counter()
        for r in rows:
            for reason in r.get('fail_reasons', []):
                causes[reason] += 1
        out['fail_reasons_count'] = dict(causes.most_common())
    return out


from collections import Counter


def _spans(mask):
    return legacy.spans(np.asarray(mask, dtype=bool))


def score_strict(trace, dt=0.002, early_reset=False, target_deg=90.0, straight=False, min_air_ms=250.0,
                 max_gap_exclusive_ms=40.0, max_bilateral_reflow_ms=0.0, peak_max_exclusive_N=1350.0,
                 min_flex_exclusive_rad=0.12, min_turn_deg=85.0, max_turn_deg=95.0, yaw0=None):
    """J94 严格评分：按物理区间数累计时长（dt 秒/区间），不使用端点数 len-1。

    主飞行按旧规则取完整落在 [1.00, 2.20] s 内最长连续双轮卸载段；
    时间戳区间 k 覆盖 [k*dt, (k+1)*dt)，起跳时刻为 a*dt，首次触地区间为 b（时刻 b*dt）。
    """
    arr = np.asarray(trace, dtype=np.float64)
    n = arr.shape[0] if arr.ndim == 2 else 0
    base_fail = []
    if arr.ndim != 2 or arr.shape[1] < 9 or n == 0:
        return dict(passed=False, strict_pass=False, landing=False, missing=True, finite=False,
                    early_reset=bool(early_reset), fall=True, fail_reasons=['bad_shape'],
                    bilateral_reflow_intervals=1500, bilateral_reflow_strict=False, gap_ms=3000.0, peak_N=float('nan'))
    finite = bool(np.isfinite(arr).all())
    if not finite:
        return dict(passed=False, strict_pass=False, landing=False, missing=True, finite=False,
                    early_reset=bool(early_reset), fall=True, fail_reasons=['nonfinite'],
                    bilateral_reflow_intervals=1500, bilateral_reflow_strict=False, gap_ms=3000.0, peak_N=float('nan'))
    left, right, z, vz, yaw_rad = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    up, knee, leg_spd = arr[:, 5], arr[:, 6], arr[:, 7]
    fwd = arr[:, 8] if arr.shape[1] > 8 else np.zeros(n)
    nonwheel = arr[:, 9] if arr.shape[1] > 9 else np.zeros(n)
    wheel_spd = arr[:, 12] if arr.shape[1] > 12 else np.zeros(n)

    yaw0 = float(yaw_rad[0]) if yaw0 is None else float(yaw0) if yaw0 is None else float(yaw0)
    yaw_rel_deg = np.degrees(np.unwrap(yaw_rad - yaw0))
    load_th = 5.0
    air = (left < load_th) & (right < load_th)

    min_len = int(round(min_air_ms / 1000.0 / dt))
    win_lo, win_hi = int(round(1.0 / dt)), int(round(2.2 / dt))
    flights = [(i, j) for i, j in _spans(air) if i >= win_lo and j < n and j <= win_hi and (j - i) >= min_len]

    # T1 / 诊断用：全回合搜索首个持续 >=100ms 的有效起跳（不改变主评分窗口）
    t1_min_len = int(round(0.1 / dt))
    t1_flights_all = [(i, j) for i, j in _spans(air) if (j - i) >= t1_min_len and i >= int(round(0.1 / dt))]

    res = {
        'finite': True,
        'early_reset': bool(early_reset),
        'trace_intervals': int(n),
        'duration_s': float(n * dt),
    }

    if not flights:
        res.update(passed=False, strict_pass=False, landing=False, missing=True, fall=bool(early_reset or z.min() < 0.25 or up.min() < 0.7),
                   fail_reasons=['missing_flight_window'] + (['early_reset'] if early_reset else []),
                   flight_ms=0.0, gap_ms=float('nan'), peak_N=float('nan'), flex_deg=float('nan'),
                   air_deg=float('nan'), final_deg=float('nan'))
        return res

    a, b = max(flights, key=lambda p: (p[1] - p[0], -p[0]))
    # 初始接地沉降完成时刻：首次出现连续 >=100ms 双轮均 >=5N 的起始下标（纯载荷信号定义，不用时钟）
    settle_len = int(round(0.1 / dt))
    settled_idx = 0
    bi_support = (left >= load_th) & (right >= load_th)
    for i, j in _spans(bi_support):
        if (j - i) >= settle_len:
            settled_idx = i
            break

    # 主飞行前的有效起跳段（排除初始接地前的重置瞬态）：任何 >= min_air_ms 且起跳不早于沉降完成的更早段
    prior_min_i = max(settled_idx, int(round(0.5 / dt)))
    prior_valid = [(i, j) for i, j in _spans(air) if i >= prior_min_i and j <= a and (j - i) >= min_len and i < a]
    prior_jump = any(j <= a for (i, j) in prior_valid)
    prior_100 = [(i, j) for i, j in _spans(air) if i >= prior_min_i and j <= a and (j - i) >= t1_min_len and i < a]

    # 各轮自首次承重起（不早于 b）最长连续卸载
    gaps = []
    for f in (left, right):
        idx = np.flatnonzero(f[b:] >= load_th)
        if not len(idx):
            gaps.append(n - b)
        else:
            first = idx[0]
            gaps.append(int(max((j - i for i, j in _spans(f[b + first:] < load_th)), default=0)))
    left_loaded = bool(len(np.flatnonzero(left[b:] >= load_th)))
    right_loaded = bool(len(np.flatnonzero(right[b:] >= load_th)))
    gap_ms = float(max(gaps) * dt * 1000.0)

    # 首次触地（区间 b）之后任意双轮同时低于 5 N 的区间总数及最长连续段
    bi_after = air[b:]
    bi_reflow_intervals = int(bi_after.sum())
    bi_reflow_max_run = int(max((j - i for i, j in _spans(bi_after)), default=0))
    bi_reflow_ms = float(bi_reflow_max_run * dt * 1000.0)

    peak = float((left + right)[b:].max())
    peak_all = float((left + right).max())
    n200 = int(round(0.2 / dt))
    n300 = int(round(0.3 / dt))
    flex_rad = float(knee[b] - knee[b:b + n200].min())
    air_deg = float(yaw_rel_deg[b - 1] - yaw_rel_deg[a - 1])
    final_deg = float(yaw_rel_deg[-n300:].mean())
    pre_deg = float(np.abs(yaw_rel_deg[:a]).max())
    post_deg = float(np.abs(yaw_rel_deg[b:] - yaw_rel_deg[b]).max())
    z_min = float(z.min())
    up_min = float(up.min())
    z_end = float(z[-1])
    vz_tail_max = float(np.abs(vz[-n200:]).max())
    tail_bi_support = bool(np.all((left[-n200:] >= load_th) & (right[-n200:] >= load_th)))
    fall = bool((z_min < 0.25) or (up_min < 0.7) or early_reset or not finite)

    pre_lo = max(0, a - int(round(0.3 / dt)))
    pre_hi = max(0, a - int(round(0.1 / dt)))
    pre_speed = float(fwd[pre_lo:pre_hi].mean()) if pre_hi > pre_lo else 0.0

    res.update(
        missing=False,
        t_takeoff_s=float(a * dt),
        t_touchdown_s=float(b * dt),
        flight_ms=float((b - a) * dt * 1000.0),
        prior_jump=bool(prior_jump),
        prior_jump_count=int(len(prior_valid)),
        settled_idx_interval=int(settled_idx),
        prior_air_100_count=int(len(prior_100)),
        bilateral_reflow_intervals=bi_reflow_intervals,
        bilateral_reflow_ms=bi_reflow_ms,
        bilateral_reflow_strict=bool(bi_reflow_intervals == 0 and bi_reflow_ms <= max_bilateral_reflow_ms + 1e-9),
        left_loaded_after_touch=left_loaded,
        right_loaded_after_touch=right_loaded,
        left_gap_ms=float(gaps[0] * dt * 1000.0),
        right_gap_ms=float(gaps[1] * dt * 1000.0),
        gap_ms=float(gap_ms),
        peak_N=peak,
        peak_all_N=peak_all,
        flex_rad=flex_rad,
        flex_deg=float(np.degrees(flex_rad)),
        air_deg=air_deg,
        final_deg=final_deg,
        heading=final_deg,
        pre_deg=pre_deg,
        pre=pre_deg,
        post_deg=post_deg,
        post=post_deg,
        pre_speed_mps=pre_speed,
        z_min_m=z_min,
        up_min=up_min,
        final_z_m=z_end,
        tail_vz_max_mps=vz_tail_max,
        tail_bilateral_support=tail_bi_support,
        fall=fall,
        nonwheel_max_N=float(nonwheel.max()),
        leg_speed_max=float(leg_spd.max()),
        wheel_speed_max=float(wheel_spd.max()),
    )

    reasons = []
    if early_reset:
        reasons.append('early_reset')
    if prior_jump:
        reasons.append('prior_jump_segment')
    if (b - a) < int(round(min_air_ms / (1000.0 * dt))):
        reasons.append('flight_too_short')
    if not (left_loaded and right_loaded):
        reasons.append('single_wheel_never_loaded')
    if max(gaps) >= int(round(max_gap_exclusive_ms / (1000.0 * dt))):
        reasons.append('single_wheel_gap_ge_40ms')
    if bi_reflow_intervals > 0 or bi_reflow_ms > max_bilateral_reflow_ms:
        reasons.append('bilateral_reflow_after_touchdown')
    if peak >= peak_max_exclusive_N:
        reasons.append('peak_ge_1350N')
    if flex_rad <= min_flex_exclusive_rad:
        reasons.append('flex_le_0.12rad')
    if z_min <= 0.25:
        reasons.append('z_min_le_0.25')
    if up_min <= 0.7:
        reasons.append('up_min_le_0.7')
    if z_end <= 0.40:
        reasons.append('final_z_le_0.40')
    if vz_tail_max >= 0.15:
        reasons.append('tail_vz_ge_0.15')
    if not tail_bi_support:
        reasons.append('tail_not_bilateral_support')

    landing_ok = not (early_reset or reasons)

    turn_reasons = []
    eps_inc = 1e-9  # inclusive bound floating-point tolerance only
    if straight:
        if abs(final_deg) >= 10.0:
            turn_reasons.append('straight_heading_out_of_range')
    else:
        if not (min_turn_deg - eps_inc <= air_deg <= max_turn_deg + eps_inc):
            turn_reasons.append('air_angle_out_of_85_95')
        if not (min_turn_deg - eps_inc <= final_deg <= max_turn_deg + eps_inc):
            turn_reasons.append('final_angle_out_of_85_95')
    if pre_deg > 10.0:
        turn_reasons.append('pre_yaw_gt_10')
    if post_deg > 10.0:
        turn_reasons.append('post_yaw_gt_10')
    if not (0.35 - eps_inc <= pre_speed <= 0.65 + eps_inc):
        turn_reasons.append('pre_speed_out_of_range')

    all_reasons = reasons + turn_reasons
    res['landing'] = bool(landing_ok)
    res['turn_ok'] = not turn_reasons
    res['passed'] = bool(landing_ok and not turn_reasons)
    res['strict_pass'] = res['passed']
    res['fail_reasons'] = all_reasons
    return res


def score_j92_compat(trace):
    arr = np.asarray(trace, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1210 or not np.isfinite(arr).all():
        return dict(passed=False, missing=True)
    # landing.score expects 8 cols: left,right,z,v,yaw,up,knee,speed
    cols = np.column_stack([arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6], arr[:, 7]])
    return legacy.score(cols, 'C')


def t1_liftoff_info(trace, dt=0.002):
    """T1 诊断：全回合搜索连续双轮卸载 >=100ms 的首次有效起跳（忽略前 100ms 重置瞬态）。"""
    arr = np.asarray(trace, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or not np.isfinite(arr).all():
        return dict(valid_liftoff=False, liftoff_ms=None)
    air = (arr[:, 0] < 5.0) & (arr[:, 1] < 5.0)
    min_len = int(round(0.1 / dt))
    min_start = int(round(0.1 / dt))
    sp = [(i, j) for i, j in _spans(air) if i >= min_start and (j - i) >= min_len]
    if not sp:
        return dict(valid_liftoff=False, liftoff_ms=None)
    i, j = sp[0]
    # first touchdown after liftoff
    land_idx = np.flatnonzero(~air[i:])
    t_touch = float((i + land_idx[0]) * dt) if len(land_idx) else None
    return dict(valid_liftoff=True, liftoff_ms=float(i * dt * 1000.0), air_duration_ms=float((j - i) * dt * 1000.0),
                t_touchdown_s=t_touch)
