import unittest
import numpy as np
import torch
import mujoco as mj

from methods.landing import model as base_model, reset as base_reset, loads
from methods.j94.config import build_config, verify_baseline_hashes
from methods.j94.scoring import score_strict, score_j92_compat, t1_liftoff_info
from methods.j94.observation import (
    HOME_Q, SCALE_NP, NOISE_HW_NP, WHITELIST_IDX, MASKED_IDX, WHITELIST_DIM,
    ActionMap, YawEstimator, ObsHistory, DelayQueue, build_frame_np, whitelist_np,
)


def synth_trace(left_tail=600.0, right_tail=600.0, air_start_ms=1100.0, air_end_ms=1460.0,
                net_turn_deg=90.0, pre_turn_deg=3.0, post_drift_deg=2.0, flex_rad=0.22, peak_N=1000.0):
    """构造满足 J94 严格规则的合成 2ms 轨迹（1500 区间）。"""
    dt = 0.002
    n = 1500
    a = int(round(air_start_ms / (dt * 1000)))
    b = int(round(air_end_ms / (dt * 1000)))
    tr = np.zeros((n, 13), dtype=float)
    tr[:, 0] = left_tail
    tr[:, 1] = right_tail
    tr[:, 2] = 0.46
    tr[:, 3] = 0.0
    yaw0 = 0.01  # 非零初始航向用于验证相对解缠
    t = np.arange(n) * dt
    # yaw relative: pre-turn before a, linear turn during air, small post drift after b
    yaw_rel = np.zeros(n)
    pre_mask = np.arange(n) < a
    yaw_rel[pre_mask] = np.linspace(0.0, np.deg2rad(pre_turn_deg), pre_mask.sum())
    air_len = b - a
    yaw_rel[a:b] = np.deg2rad(pre_turn_deg) + np.deg2rad(net_turn_deg - pre_turn_deg) * (np.arange(air_len) + 1) / air_len
    yaw_rel[b:] = np.deg2rad(net_turn_deg) + np.deg2rad(post_drift_deg) * (1 - np.exp(-(np.arange(n - b)) / 50.0))
    tr[:, 4] = yaw0 + yaw_rel
    tr[:, 5] = 0.99
    tr[:, 6] = -1.45
    # flexion dip right after touchdown over first 120ms
    dip_n = int(round(0.12 / dt))
    tr[b:b + dip_n, 6] -= np.sin(np.pi * np.arange(dip_n) / dip_n) * flex_rad
    tr[:, 7] = 2.0
    tr[:, 8] = 0.5
    tr[a:b, 0] = 0.0
    tr[a:b, 1] = 0.0
    # impact peak right at touchdown interval b (total peak_N split equally)
    tr[b, 0] = peak_N * 0.5
    tr[b, 1] = peak_N * 0.5
    # knee tail dips only transiently; ensure tail min returns above threshold
    return tr


class TestJ94Scoring(unittest.TestCase):
    def assert_strict(self, tr, expected, **kw):
        r = score_strict(tr, **kw)
        self.assertEqual(r['strict_pass'], expected, msg=f"reasons={r.get('fail_reasons')}, metrics={ {k: r.get(k) for k in ('flight_ms','gap_ms','bilateral_reflow_ms','peak_N','flex_rad','air_deg','final_deg','pre_deg','post_deg','pre_speed_mps')} }")
        return r

    def test_nominal_synthetic_passes_and_j92_compat(self):
        tr = synth_trace()
        self.assert_strict(tr, True)
        r = score_j92_compat(tr)
        self.assertIn('passed', r)

    def test_no_jump_and_missing_preserved_denominator(self):
        tr = np.tile([500, 500, 0.46, 0, 0, 0.99, -1.5, 2, 0.5, 0, 0, 0, 0], (1500, 1))
        r = score_strict(tr)
        self.assertFalse(r['passed'])
        self.assertTrue(r['missing'])

    def test_initial_drop_before_1s_not_counted_as_main_flight(self):
        # bilateral unload for 260 ms from 0.10 to 0.36 s (initial drop) plus normal flight in window -> passes,
        # and if only early drop with flight outside window -> missing
        tr = synth_trace(air_start_ms=1050, air_end_ms=1410)
        tr[int(0.10 / 0.002):int(0.36 / 0.002), 0:2] = 0.0
        self.assert_strict(tr, True)
        # early hop >=250 ms before main flight is flagged as prior_jump
        tr2 = tr.copy()
        tr2[int(0.80 / 0.002):int(0.90 / 0.002), 0:2] = 0.0  # 100 ms prior hop (<250ms): prior_jump False
        self.assert_strict(tr2, True)

    def test_prior_valid_jump_before_main_flight_fails(self):
        tr = synth_trace(air_start_ms=1250, air_end_ms=1600)  # 350ms main flight (ends 1.6s within window)
        # earlier 260ms valid jump at 0.85..1.11s partially overlaps window start? put at 0.80..1.06 (260ms, ends >1.0 -> not complete inside window)
        tr[int(0.70 / 0.002):int(0.965 / 0.002), 0:2] = 0.0  # 265 ms prior flight ends 0.965s < 1.0s
        r = score_strict(tr)
        self.assertFalse(r['strict_pass'])
        self.assertTrue(r['prior_jump'])
        self.assertIn('prior_jump_segment', r['fail_reasons'])

    def test_two_flights_longest_selected_and_prior_checked(self):
        tr = synth_trace(air_start_ms=1050, air_end_ms=1290)  # 240 ms too short -> missing
        r = score_strict(tr)
        self.assertFalse(r['passed'])
        self.assertTrue(r['missing'])
        # second flight 1400..1660 (260ms) longest in window, first 1050..1290 (240ms) not >= min_air
        tr[int(0.7 / 0.002):int(0.7 / 0.002), 0] = 600  # noop
        tr2 = synth_trace(air_start_ms=1050, air_end_ms=1300)  # 250ms prior complete inside window
        tr2[int(1.45 / 0.002):int(1.78 / 0.002), 0:2] = 0.0
        r2 = score_strict(tr2)
        self.assertFalse(r2['strict_pass'])
        self.assertTrue(r2['prior_jump'])

    def test_single_wheel_38_40_42ms(self):
        for ms, ok in ((38, True), (40, False), (42, False)):
            tr = synth_trace()
            # unload left wheel for ms starting at b+30ms (after first touchdown and first load)
            b = int(1.46 / 0.002)
            start = b + 15
            cnt = int(round(ms / 2))
            tr[start:start + cnt, 0] = 0.0
            self.assert_strict(tr, ok)

    def test_single_wheel_never_loaded_fails(self):
        tr = synth_trace()
        # after b=730 (1.46s) right never loads again: set right=0 from b onward (flight ends at 730)
        tr[730:, 1] = 0.0
        r = score_strict(tr)
        self.assertFalse(r['strict_pass'])
        self.assertFalse(r['right_loaded_after_touch'])
        self.assertIn('single_wheel_never_loaded', r['fail_reasons'])

    def test_bilateral_2ms_reflow_after_touchdown_fails(self):
        tr0 = synth_trace()
        self.assert_strict(tr0, True)
        b = 730
        for k, expected in ((1, False), (2, False), (3, False)):
            tr = tr0.copy()
            tr[b + 20:b + 20 + k, 0:2] = 0.0
            r = score_strict(tr)
            self.assertEqual(r['strict_pass'], expected)
            self.assertEqual(r['bilateral_reflow_ms'], k * 2.0)

    def test_tail_hanging_and_tail_unloaded_fail(self):
        # tail both unloaded last 50 ms -> fails both per-wheel 40ms and tail bilateral support
        tr = synth_trace()
        tr[-25:, 0:2] = 0.0
        self.assert_strict(tr, False)
        # one wheel unloaded last 38ms: per-wheel gap passes, but tail bilateral support fails
        tr2 = synth_trace()
        tr2[-19:, 1] = 0.0
        self.assert_strict(tr2, False)

    def test_load_threshold_4p99_vs_5N(self):
        # single wheel unload via 4.99 vs 5.0 at threshold duration 20ms (10 intervals)
        tr = synth_trace()
        b = 730
        tr[b + 20:b + 30, 0] = 4.99
        r499 = score_strict(tr)
        self.assertEqual(r499['left_gap_ms'], 20.0)
        tr2 = synth_trace()
        tr2[b + 20:b + 30, 0] = 5.0
        r500 = score_strict(tr2)
        self.assertEqual(r500['left_gap_ms'], 0.0)
        # 40ms of 4.99 vs 5.0 at 40ms threshold
        tr3 = synth_trace(); tr3[b + 20:b + 40, 0] = 4.99
        self.assertFalse(score_strict(tr3)['strict_pass'])
        tr4 = synth_trace(); tr4[b + 20:b + 40, 0] = 5.0
        self.assertTrue(score_strict(tr4)['strict_pass'])

    def test_peak_1349p9_vs_1350N(self):
        for peak, expected in ((1349.9, True), (1350.0, False)):
            self.assert_strict(synth_trace(peak_N=peak), expected)

    def test_flex_boundary_0p12rad_exclusive(self):
        # construct flexion dip exactly 0.12 vs 0.1201 using explicit knee values
        tr = synth_trace(flex_rad=0.0)
        b = 730
        tr[b:, 6] = 0.12
        tr[b + 1:b + 11, 6] = 0.0  # exact float difference 0.12 - 0.0 -> fails exclusive
        self.assertFalse(score_strict(tr)['strict_pass'])
        tr2 = tr.copy()
        tr2[b + 1:b + 11, 6] = -0.00001
        self.assertTrue(score_strict(tr2)['strict_pass'])

    def test_turn_85_95_inclusive_and_yaw_wrap(self):
        for angle, expected in ((85.0, True), (95.0, True), (84.99, False), (95.01, False)):
            # exact yaw control: yaw[a-1]=pre, yaw[b-1]=pre+angle so air_deg exact; final mean within [85,95]
            tr = synth_trace(net_turn_deg=angle, pre_turn_deg=0.0, post_drift_deg=0.0)
            r = score_strict(tr)
            self.assertAlmostEqual(r['air_deg'], angle, places=6)
            self.assertEqual(r['strict_pass'], expected, msg=f'angle={angle} reasons={r["fail_reasons"]} final={r["final_deg"]}')
        # yaw crossing ±π: absolute yaw near π at reset
        tr = synth_trace(net_turn_deg=90.0)
        yaw_wrap = np.pi - 0.3 + (tr[:, 4] - tr[0, 4])
        tr[:, 4] = np.angle(np.exp(1j * yaw_wrap))  # wrapped to [-π,π]
        self.assert_strict(tr, True)

    def test_forward_speed_window(self):
        for v, ok in ((0.35, True), (0.65, True), (0.349, False), (0.651, False)):
            tr = synth_trace()
            tr[:, 8] = v
            self.assert_strict(tr, ok)

    def test_early_reset_and_nonfinite_fail(self):
        tr = synth_trace()
        r = score_strict(tr, early_reset=True)
        self.assertFalse(r['strict_pass'])
        self.assertTrue(r['early_reset'])
        tr2 = tr.copy()
        tr2[900, 2] = np.nan
        r2 = score_strict(tr2)
        self.assertFalse(r2['strict_pass'])
        self.assertFalse(r2['finite'])

    def test_physical_interval_count_not_endpoint_count(self):
        # 20 intervals of 2ms starting at control boundary k: 20 intervals = 40ms even if indices span len 20 vs 21
        tr = synth_trace()
        b = 730
        # 19 intervals of unload (38ms) bounded by load -> span length 19
        tr[b + 5:b + 5 + 19, 0] = 0.0
        r = score_strict(tr)
        self.assertAlmostEqual(r['left_gap_ms'], 38.0)
        self.assertTrue(r['strict_pass'])

    def test_t1_full_episode_search_sees_jump_before_1s(self):
        tr = synth_trace(air_start_ms=800.0, air_end_ms=1160.0)
        self.assertFalse(score_strict(tr)['passed'])  # outside official window
        info = t1_liftoff_info(tr)
        self.assertTrue(info['valid_liftoff'])
        self.assertAlmostEqual(info['liftoff_ms'], 800.0, places=3)


class TestJ94Observation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = build_config()
        cls.m = base_model(True)
        cls.d = mj.MjData(cls.m)
        base_reset(cls.m, cls.d)

    def test_config_and_baseline_hashes(self):
        self.assertEqual(len(self.cfg['observation']['whitelist_indices']), WHITELIST_DIM)
        self.assertEqual(set(self.cfg['observation']['whitelist_indices']).intersection({33, 34}), set())
        hashes = verify_baseline_hashes(self.cfg)
        for k, v in hashes.items():
            if isinstance(v, dict) and 'hash_match' in v:
                self.assertTrue(v['hash_match'], msg=k)

    def test_36_dim_layout_noise_then_scale_and_wheel_zero(self):
        # place robot rotated to verify gravity projection and body frame angular velocity
        self.d.qpos[3:7] = [np.cos(0.3), 0.0, 0.0, np.sin(0.3)]
        self.d.qpos[7:15] = HOME_Q + np.array([0.1, -0.2, 0.3, 2.5, -0.1, 0.1, -0.3, -4.0])
        self.d.qvel[3:6] = [0.5, -0.6, 0.7]
        self.d.qvel[6:14] = np.arange(8) * 0.5
        mj.mj_forward(self.m, self.d)
        last_u = np.arange(8) * 0.1
        f0 = build_frame_np(self.d, last_u, noise_u=None, step_idx=0)
        self.assertAlmostEqual(f0[35], self.d.qpos[2] * 2.0, places=5)
        np.testing.assert_allclose(f0[0:3], self.d.qvel[3:6] * 0.25)
        R = self.d.xmat[1].reshape(3, 3)
        np.testing.assert_allclose(f0[3:6], -R[2])
        # noise-free wheel position slots (indices 12, 16) are 0*scale=0
        self.assertEqual(f0[9 + 3], 0.0)
        self.assertEqual(f0[9 + 7], 0.0)
        # apply full +hw noise -> wheel slots become ±0.01, ang vel noise ±0.2*0.25 = ±0.05
        f_pos = build_frame_np(self.d, last_u, noise_u=np.ones(36), step_idx=0)
        self.assertAlmostEqual(f_pos[9 + 3], 0.01, places=6)
        self.assertAlmostEqual(f_pos[0] - f0[0], 0.2 * 0.25, places=6)
        self.assertAlmostEqual(f_pos[35] - f0[35], 0.02 * 2.0, places=6)

    def test_whitelist_and_history_reset_fill(self):
        obs = np.arange(36, dtype=float)
        h = ObsHistory(10)
        h.reset(obs)
        self.assertEqual(h.frames.shape, (10, 36))
        w = h.whitelisted_np()
        self.assertEqual(w.shape, (10, WHITELIST_DIM))
        self.assertTrue(np.all(w[:, :] == obs[WHITELIST_IDX][None, :]))
        # verify masked indices are not in whitelist
        for idx in MASKED_IDX:
            self.assertNotIn(int(idx), WHITELIST_IDX)

    def test_yaw_estimator_integrates_only_gyro_and_gravity(self):
        est = YawEstimator()
        est.reset()
        # pure yaw rotation of +1 rad/s around world z: gyro body = [0,0,1], gravity body = [0,0,-1] -> scale 0.25 and 1
        frame = np.zeros(36)
        frame[0:3] = np.array([0, 0, 1.0]) * 0.25
        frame[3:6] = np.array([0, 0, -1.0])
        for _ in range(100):
            est.update_np(frame)
        self.assertAlmostEqual(est.yaw, 2.0, places=5)  # 1.0 rad/s * 2.0s = 2.0 rad
        # under roll=0.3 rad gravity tilt, vertical world rate projection remains ~0.99 of yaw rate
        est.reset()
        cr, sr = np.cos(0.3), np.sin(0.3)
        # body rotated by roll about x: gravity in body = R^T [0,0,-1] = [0, -sin?] compute directly
        R = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        g_b = R.T @ np.array([0, 0, -1.0])
        frame[3:6] = g_b
        frame[0:3] = np.array([0, 0, 1.0]) * 0.25  # body z angular vel
        for _ in range(10):
            y = est.update_np(frame)
        self.assertTrue(np.isfinite(y))

    def test_action_affine_bounds_and_inverse(self):
        amap = ActionMap(self.m)
        u = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=float)
        ctrl = amap.u_to_ctrl(u)
        for j in range(8):
            self.assertGreaterEqual(ctrl[j], self.m.jnt_range[1 + j, 0] - 1e-6)
            self.assertLessEqual(ctrl[j], self.m.jnt_range[1 + j, 1] + 1e-6)
        np.testing.assert_allclose(amap.ctrl_to_u(ctrl), u, atol=1e-6)
        self.assertTrue(np.all(np.abs(amap.u_to_ctrl(np.array([0, 0, 0, 1, 0, 0, 0, -1])))[ [3,7] ] - 30.0) < 1e-9)

    def test_delay_queue_fifo_initial_standing_and_delay_steps(self):
        dq = DelayQueue(3)
        # delay=1 at first push returns standing initial ctrl
        c1 = np.array([0.1, 1.0, -1.4, 5.0, 0.1, 1.0, -1.4, 5.0])
        np.testing.assert_allclose(dq.push_and_get(c1, 1), HOME_Q)
        c2 = c1 + 1.0
        np.testing.assert_allclose(dq.push_and_get(c2, 1), c1)
        np.testing.assert_allclose(dq.push_and_get(c2, 0), c2)
        # hidden from policy: policy signature only takes history and intent (verified in policy tests)


class EventStepExtractionTest(unittest.TestCase):
    def test_reset_drop_not_liftoff_and_touch_localized(self):
        from methods.j94.sim import _first_liftoff_ctrl, _first_touch_ctrl
        L = 150
        ld = np.zeros((L, 10, 2), dtype=np.float32)
        # substeps 0..9 (control steps 0..1): reset drop airborne
        # control steps 2..53: supported on ground
        ld[:2] = 0.0
        ld[2:54] = 200.0
        # brief 80 ms bounce at control step 10 (40 substeps) -> must NOT count as liftoff
        ld[10] = 0.0
        ld[11] = 200.0
        # main flight from control step 54 through control step 71 (180 ms? use 18 steps = 360 ms)
        ld[54:72] = 0.0
        # touchdown at control step 72, substep 4 (72.4 control steps)
        ld[72, :4] = 0.0
        ld[72, 4:] = 300.0
        ld[73:] = 200.0
        # small reflow later must not overwrite touch
        ld[100:103] = 0.0
        ls = _first_liftoff_ctrl(ld)
        ts = _first_touch_ctrl(ld)
        self.assertEqual(ls, 54)
        self.assertEqual(ts, 72)
        # walk episode with no >=100ms air returns None
        ld_walk = np.full((150, 10, 2), 150.0, dtype=np.float32)
        ld_walk[:1] = 0.0
        self.assertIsNone(_first_liftoff_ctrl(ld_walk))
        self.assertIsNone(_first_touch_ctrl(ld_walk))

    def test_soft_reward_with_bearing_prob_grad(self):
        from methods.j94.reward import init_reward_stage, step_reward
        s = torch.zeros(4, 68)
        s[:, 2] = 1.0
        s[:, 5] = 1.0
        s[:, 6] = 1.0
        s[:, 3] = -1.0
        r = init_reward_stage(4, 'cpu')
        bp = torch.full((4, 2), 0.4, requires_grad=True)
        u = torch.zeros(4, 8, requires_grad=True)
        out, _, _, _ = step_reward(s, s, u, torch.ones(4, 10, 2) * 0.2, bp, None,
                                   torch.zeros(4), torch.full((4,), 0.5), torch.ones(4), r, hard=False)
        out.sum().backward()
        self.assertIsNotNone(bp.grad)
        self.assertTrue(torch.isfinite(bp.grad).all())


if __name__ == '__main__':
    unittest.main()
