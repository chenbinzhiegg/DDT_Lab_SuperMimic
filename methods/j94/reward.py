import numpy as np
import torch

from methods.j94.state import (
    S_GRAV, S_VEL, S_OMEGA, S_Z, S_LEGQ, S_UQ, S_YAW, LEG_Q_LOW, LEG_Q_HIGH, leg_fk_body_torch,
)

# Rotation of body in world from quaternion q = (w,x,y,z): we only need body forward x-axis world xy projection
def body_forward_xy(quat):
    w, x, y, z = quat.unbind(-1)
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w * z)
    n = torch.sqrt(fx * fx + fy * fy + 1e-8)
    return fx / n, fy / n


def init_reward_stage(B, device, dtype=torch.float32):
    z = lambda: torch.zeros(B, device=device, dtype=dtype)
    return dict(
        max_pre=z(), flight_t=z(), liftoff_yaw=z(), touch_yaw=z(), post_dev=z(),
        landed_once=z(), flight_reward_done=z(), jump_ever=z(),
        no_go_air_ms=z(), pen_no_go_done=z(), gap_L_ms=z(), gap_R_ms=z(),
        pen_gap_L_done=z(), pen_gap_R_done=z(), pen_bi_done=z(), fell_once=z(),
        settled=z(), t_ctrl=z(),
    )


def G(e, s):
    return torch.exp(-((e / s) ** 2))


def P(e, s):
    return torch.clamp(e / s, min=0.0, max=4.0) ** 2


def step_reward(s_prev, s_next, u_exec, sub_loads, bearing_prob, done_prob, target_rad, speed_cmd, go,
                stage, hard=False, no_go_mode=None, interface='task', ref_next=None,
                timeout_now=None):
    """Compute analytic reward for transition s_prev --u_exec--> s_next (one 20 ms step).

    All inputs tensors on same device. Angles for P/G in degrees where specified (yaw in s is radians).
    sub_loads: (B,10,2) in 1000 N units (nonnegative predicted or real load/1000).
    bearing_prob: (B,2) in [0,1] per-wheel bearing probability/fraction.
    Returns (reward (B,), next_stage dict, parts dict of tensors, unrequested_end (B,) float).
    """
    B = s_next.shape[0]
    dev, dt = s_next.device, s_next.dtype
    st = {k: v for k, v in stage.items()}
    st['t_ctrl'] = st['t_ctrl'] + 1.0
    load_th_norm = 0.005  # 5 N / 1000 N

    if hard:
        air_wheel = (sub_loads * 1000.0 < 5.0).to(dt)          # (B,10,2) exact binary from loads
        air_prob = (air_wheel[:, :, 0] * air_wheel[:, :, 1]).mean(dim=1)  # fraction of substeps both <5N
        w_air_frac = air_wheel.mean(dim=1)                     # per-wheel air fraction in this 20ms interval
        bi_support_step = 1.0 - air_prob
    elif bearing_prob is not None:
        # Soft per-wheel bearing fraction predicted by WM (B,2 in [0,1]); unloaded fraction is its complement.
        w_bear = torch.clamp(bearing_prob, 0.0, 1.0)
        w_air_frac = 1.0 - w_bear
        air_prob = w_air_frac[:, 0] * w_air_frac[:, 1]
        bi_support_step = torch.clamp(1.0 - air_prob, 0.0, 1.0)
    else:
        # differentiable soft probabilities from predicted substep loads
        lN = sub_loads * 1000.0
        pw_air = torch.sigmoid((5.0 - lN) / 2.0)
        air_prob = (pw_air[:, :, 0] * pw_air[:, :, 1]).mean(dim=1)
        w_air_frac = pw_air.mean(dim=1)
        bi_support_step = torch.clamp(1.0 - air_prob, 0.0, 1.0)

    # orientation & yaw
    g_b = s_next[:, S_GRAV]
    up_z = torch.clamp(-g_b[:, 2], -1.0, 1.0)
    tilt_deg = torch.rad2deg(torch.arccos(up_z if hard else up_z.clamp(-1 + 1e-6, 1 - 1e-6)))
    yaw_deg = torch.rad2deg(s_next[:, S_YAW])
    prev_yaw_deg = torch.rad2deg(s_prev[:, S_YAW])
    yaw_rate = (yaw_deg - prev_yaw_deg) / 0.02
    # wrap relative yaw rate into [-180,180] deg per 20ms to be safe (not near wrap for 90deg turns)
    yaw_rate = torch.clamp(yaw_rate, -100.0, 100.0)

    fx, fy = body_forward_xy(s_next[:, 0:4])
    vx_fwd = s_next[:, S_VEL][:, 0] * fx + s_next[:, S_VEL][:, 1] * fy
    vz_up = s_next[:, S_VEL][:, 2]
    om_b = s_next[:, S_OMEGA]

    # joint limit excess normalized by joint range
    q_leg = s_next[:, S_LEGQ]
    lo = torch.tensor(LEG_Q_LOW, device=dev, dtype=dt)
    hi = torch.tensor(LEG_Q_HIGH, device=dev, dtype=dt)
    excess = torch.clamp(q_leg - hi, min=0.0) + torch.clamp(lo - q_leg, min=0.0)
    limit_excess_sq = ((excess / (hi - lo)) ** 2).mean(dim=-1)

    a = u_exec
    a_prev = s_prev[:, 28:36]
    smooth = (a - a_prev).square().mean(dim=-1)

    r_always = 0.5 * G(tilt_deg, 12.0) - 0.05 * smooth - 0.2 * limit_excess_sq

    # settling flag from actual support (ignore initial drop before ground support established)
    supported_frac = 1.0 - air_prob
    st['settled'] = torch.clamp(st['settled'] + (supported_frac > 0.5).to(dt) * (1.0 - st['settled']), 0.0, 1.0) if hard else torch.clamp(st['settled'] + supported_frac * 0.2 * (1.0 - st['settled']), 0.0, 1.0)

    go_eff = go  # (B,) latched go for this step (0 before request)
    # waiting & preparation
    max_pre_next = torch.maximum(st['max_pre'], torch.abs(yaw_deg) * (1.0 - st['jump_ever']))
    st['max_pre'] = max_pre_next
    r_wait = 1.0 * G(vx_fwd - speed_cmd, 0.2) - 2.0 * P(max_pre_next - 8.0, 5.0)

    # unrequested bilateral unload >40ms after initial settling -> penalty -10 once and end training episode
    unrequested_active = (1.0 - go_eff) * (st['t_ctrl'] >= 15.0).to(dt) * (1.0 - st['jump_ever'])
    after_init_window = (st['t_ctrl'] >= 15.0).to(dt)
    if hard:
        no_go_ms = torch.where((air_prob > 0.5) & (after_init_window > 0.5), st['no_go_air_ms'] + 20.0, torch.zeros_like(st['no_go_air_ms']))
    else:
        no_go_ms = (st['no_go_air_ms'] + 20.0) * air_prob * after_init_window
    st['no_go_air_ms'] = no_go_ms
    unrequested_cond = (no_go_ms > 40.0) & (st['pen_no_go_done'] < 0.5) & (unrequested_active > 0.5)
    if hard:
        pen_no_go_new = unrequested_cond.to(dt) * (1.0 - st['pen_no_go_done'])
        st['pen_no_go_done'] = torch.maximum(st['pen_no_go_done'], unrequested_cond.to(dt))
        unrequested_end = unrequested_cond.to(dt)
        r_unreq = -10.0 * pen_no_go_new
    else:
        soft_cross = torch.sigmoid((no_go_ms - 40.0) / 2.0) * unrequested_active
        r_unreq = -10.0 * soft_cross * (1.0 - st['pen_no_go_done'])
        st['pen_no_go_done'] = torch.clamp(st['pen_no_go_done'] + soft_cross, 0.0, 1.0)
        unrequested_end = torch.zeros(B, device=dev, dtype=dt)

    # flight stage (first flight after request only)
    is_new_liftoff = (air_prob > 0.5) & (st['landed_once'] < 0.5) & (st['flight_t'] <= 1e-4) & (st['jump_ever'] < 0.5)
    if hard:
        upd_liftoff = (air_prob > 0.5) & (st['landed_once'] < 0.5) & (st['jump_ever'] < 0.5)
        st['liftoff_yaw'] = torch.where(upd_liftoff & (st['flight_t'] == 0), yaw_deg, st['liftoff_yaw'])
        st['flight_t'] = torch.where(air_prob > 0.5, st['flight_t'] + 0.02, st['flight_t'])
        airborne_now = (air_prob >= 0.5).to(dt)
        # request-gated flight: must be requested to earn positive flight turn reward
        # Design: -0.3 P(累计转角−90, 10) uses air angle relative to liftoff vs goal target_deg (net target in target_rad):
        target_deg = torch.rad2deg(target_rad)
        air_ang = yaw_deg - st['liftoff_yaw']
        r_flight = (0.5 * G(tilt_deg, 10.0) - 0.3 * P(air_ang - target_deg, 10.0)) * airborne_now * go_eff * (1.0 - st['landed_once'])
        landed_pulse = (st['flight_t'] > 0.05).to(dt) * (air_prob < 0.5).to(dt) * (1.0 - st['landed_once']) * go_eff
        first_flight_for_reward = (st['jump_ever'] < 0.5).to(dt)
        r_flight = r_flight * first_flight_for_reward
        st['jump_ever'] = torch.maximum(st['jump_ever'], (air_prob > 0.5).to(dt) * go_eff)
    else:
        target_deg = torch.rad2deg(target_rad)
        liftoff_w = torch.sigmoid((air_prob - 0.5) * 20.0) * (1.0 - st['jump_ever']) * go_eff
        st['liftoff_yaw'] = st['liftoff_yaw'] * (1.0 - liftoff_w) + yaw_deg * liftoff_w
        st['flight_t'] = st['flight_t'] + 0.02 * air_prob
        airborne_soft = torch.sigmoid((air_prob - 0.5) * 20.0)
        air_ang = yaw_deg - st['liftoff_yaw']
        r_flight = (0.5 * G(tilt_deg, 10.0) - 0.3 * P(air_ang - target_deg, 10.0)) * airborne_soft * go_eff * (1.0 - st['landed_once'])
        st['jump_ever'] = torch.clamp(st['jump_ever'] + liftoff_w, 0.0, 1.0)

    # first touchdown once: +8 G(angle-target,5) + 4 G(max(0,0.25-flight_s),0.05)
    if hard:
        landed_now = (air_prob < 0.5).to(dt) * st['jump_ever'] * (1.0 - st['landed_once'])
        flight_s = st['flight_t']
        st['touch_yaw'] = torch.where(landed_now > 0.5, yaw_deg, st['touch_yaw'])
        # accumulate post deviation only after first touchdown
        post_dev_now = torch.abs(yaw_deg - st['touch_yaw'])
        st['post_dev'] = torch.where(st['landed_once'] > 0.5, torch.maximum(st['post_dev'], post_dev_now), st['post_dev'])
        st['landed_once'] = torch.maximum(st['landed_once'], landed_now)
        touch_term = landed_now * (8.0 * G(yaw_deg - torch.rad2deg(target_rad), 5.0) + 4.0 * G(torch.clamp(0.25 - flight_s, min=0.0), 0.05))
        w_post = st['landed_once']
    else:
        landed_soft = torch.sigmoid((0.35 - air_prob) * 20.0) * st['jump_ever'] * (1.0 - st['landed_once'])
        touch_event = torch.clamp(landed_soft * 4.0, 0.0, 1.0)
        flight_s = st['flight_t']
        w_touch = touch_event
        st['touch_yaw'] = st['touch_yaw'] * (1.0 - w_touch) + yaw_deg * w_touch
        post_dev_now = torch.abs(yaw_deg - st['touch_yaw'])
        st['post_dev'] = torch.where(st['landed_once'] > 0.5, torch.maximum(st['post_dev'], post_dev_now), st['post_dev'])
        st['landed_once'] = torch.clamp(st['landed_once'] + w_touch, 0.0, 1.0)
        touch_term = w_touch * (8.0 * G(yaw_deg - torch.rad2deg(target_rad), 5.0) + 4.0 * G(torch.clamp(0.25 - flight_s, min=0.0), 0.05))
        w_post = st['landed_once']

    # touchdown to end reward (only earned for requested jump landing)
    post_dev_next = torch.abs(yaw_deg - st['touch_yaw'])
    if not hard:
        st['post_dev'] = torch.where(st['landed_once'] > 0.5, torch.maximum(st['post_dev'], post_dev_next), st['post_dev'])
    peak_load_1000 = sub_loads.sum(dim=-1).max(dim=-1).values
    peak_N = peak_load_1000 * 1000.0
    r_post = (1.5 * G(yaw_deg - torch.rad2deg(target_rad), 5.0)
              + 0.5 * G(yaw_rate, 0.5)
              + 0.5 * bi_support_step
              - 2.0 * P(st['post_dev'] - 8.0, 5.0)
              - 2.0 * P(peak_N - 1100.0, 250.0)
              - 1.5 * P(vz_up - 0.20, 0.50)) * w_post * go_eff

    # reflow penalties after landing: first bilateral reflow -12; per-wheel 40ms gap -12 each wheel once
    bi_air_hard = air_prob if hard else torch.sigmoid((air_prob - 0.5) * 20.0)
    bi_reflow_ev = bi_air_hard * st['landed_once']
    if hard:
        pen_bi = (-12.0 * ((bi_reflow_ev > 0.5) & (st['pen_bi_done'] < 0.5)).to(dt))
        st['pen_bi_done'] = torch.maximum(st['pen_bi_done'], (bi_reflow_ev > 0.5).to(dt))
        gapL = torch.where(w_air_frac[:, 0] > 0.5, st['gap_L_ms'] + 20.0, torch.zeros_like(st['gap_L_ms']))
        gapR = torch.where(w_air_frac[:, 1] > 0.5, st['gap_R_ms'] + 20.0, torch.zeros_like(st['gap_R_ms']))
        st['gap_L_ms'], st['gap_R_ms'] = gapL, gapR
        pL = ((gapL >= 40.0 - 1e-6) & (st['pen_gap_L_done'] < 0.5)).to(dt) * st['landed_once']
        pR = ((gapR >= 40.0 - 1e-6) & (st['pen_gap_R_done'] < 0.5)).to(dt) * st['landed_once']
        st['pen_gap_L_done'] = torch.maximum(st['pen_gap_L_done'], ((gapL >= 40.0 - 1e-6) & (st['landed_once'] > 0.5)).to(dt))
        st['pen_gap_R_done'] = torch.maximum(st['pen_gap_R_done'], ((gapR >= 40.0 - 1e-6) & (st['landed_once'] > 0.5)).to(dt))
        r_reflow = pen_bi - 12.0 * (pL + pR)
    else:
        p_bi_s = torch.sigmoid((air_prob - 0.5) * 20.0) * st['landed_once'] * (1.0 - st['pen_bi_done'])
        st['pen_bi_done'] = torch.clamp(st['pen_bi_done'] + p_bi_s, 0.0, 1.0)
        st['gap_L_ms'] = (st['gap_L_ms'] + 20.0) * w_air_frac[:, 0]
        st['gap_R_ms'] = (st['gap_R_ms'] + 20.0) * w_air_frac[:, 1]
        pL_s = torch.sigmoid((st['gap_L_ms'] - 40.0) / 2.0) * st['landed_once'] * (1.0 - st['pen_gap_L_done'])
        pR_s = torch.sigmoid((st['gap_R_ms'] - 40.0) / 2.0) * st['landed_once'] * (1.0 - st['pen_gap_R_done'])
        st['pen_gap_L_done'] = torch.clamp(st['pen_gap_L_done'] + pL_s, 0.0, 1.0)
        st['pen_gap_R_done'] = torch.clamp(st['pen_gap_R_done'] + pR_s, 0.0, 1.0)
        r_reflow = -12.0 * (p_bi_s + pL_s + pR_s)

    # fall penalty -20 and timeout/miss penalty -12
    z_h = s_next[:, S_Z]
    up_now = -g_b[:, 2]
    if hard:
        fall_term_flag = (z_h < 0.25) | (up_now < 0.7)
        fall_now = fall_term_flag.to(dt) * (1.0 - st['fell_once'])
        st['fell_once'] = torch.maximum(st['fell_once'], fall_term_flag.to(dt))
        r_fall = -20.0 * fall_now
    else:
        fall_soft = torch.sigmoid((0.25 - z_h) * 40.0) + torch.sigmoid((0.7 - up_now) * 20.0)
        fall_soft = torch.clamp(fall_soft, 0.0, 1.0) * (1.0 - st['fell_once'])
        st['fell_once'] = torch.clamp(st['fell_once'] + fall_soft, 0.0, 1.0)
        r_fall = -20.0 * fall_soft
        fall_done_flag = None

    r_miss = torch.zeros(B, device=dev, dtype=dt)
    if timeout_now is not None:
        t_flag = timeout_now.to(dt) * (1.0 - st['landed_once'])
        # requested episodes that never jumped or never landed by time limit lose 12
        r_miss = -12.0 * t_flag * go_eff

    # no-go episodes only earn stable forward reward and no-jump penalties (no jump/turn bonuses)
    main_r = r_always + r_wait * (1.0 - st['jump_ever']) + r_flight + touch_term + r_post + r_reflow + r_fall + r_miss + r_unreq
    nogor = r_always + r_wait + r_fall + r_unreq
    if no_go_mode is not None:
        r_total = torch.where(no_go_mode > 0.5, nogor, main_r)
    else:
        r_total = main_r

    # optional reference tracking reward (full-reference interface only)
    if interface == 'ref' and ref_next is not None:
        # ref_next: (B,18) [z, sin(yaw), cos(yaw), grav3, vel_w3, om_b3, end6]
        ref_yaw = torch.atan2(ref_next[:, 1], ref_next[:, 2])
        ang_err_rad = torch.norm(g_b - ref_next[:, 3:6], dim=-1)  # chord length ~ angle rad for small angles
        head_err_deg = torch.rad2deg(torch.atan2(torch.sin(s_next[:, S_YAW] - ref_yaw), torch.cos(s_next[:, S_YAW] - ref_yaw)))
        v_err = torch.norm(s_next[:, S_VEL] - ref_next[:, 6:9], dim=-1)
        w_err = torch.norm(om_b - ref_next[:, 9:12], dim=-1)
        end_pred = leg_fk_body_torch(s_next[:, S_LEGQ])
        e_err = (torch.norm(end_pred[:, 0:3] - ref_next[:, 12:15], dim=-1) + torch.norm(end_pred[:, 3:6] - ref_next[:, 15:18], dim=-1)) * 0.5
        r_ref = (G(ang_err_rad, 0.25) + G(head_err_deg, 15.0) + G(v_err, 1.0) + G(w_err, 3.0) + G(e_err, 0.15)) / 5.0
        r_total = r_total + 1.0 * r_ref
    else:
        r_ref = torch.zeros_like(r_total)

    parts = dict(always=float(r_always.mean().detach()), wait=float(r_wait.mean().detach()),
                 flight=float(r_flight.mean().detach()), touch=float(touch_term.mean().detach()),
                 post=float(r_post.mean().detach()), reflow=float(r_reflow.mean().detach()),
                 fall=float(r_fall.mean().detach()), ref=float(r_ref.mean().detach()))
    return r_total, st, parts, unrequested_end
