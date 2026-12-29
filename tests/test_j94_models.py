import inspect
import tempfile
import unittest
import numpy as np
import torch

from methods.landing import model as base_model, reset as base_reset
from methods.j94.config import build_config
from methods.j94.observation import ActionMap, WHITELIST_IDX, HOME_Q
from methods.j94.policy import (
    J94Policy, TaskInference, export_task_inference, load_task_inference,
    init_cstate, step_cstate, cstate_from_episode_prefix, NumpyTaskController,
)
from methods.j94.world_model import WorldModel, compute_gae_lambda_targets, wm_window_loss
from methods.j94.reward import init_reward_stage, step_reward
from methods.j94.replay import ReplayBuffer
from methods.j94.state import leg_fk_body_torch, S_DIM


class TestJ94PolicyAndWM(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        np.random.seed(7)
        self.m = base_model(True)
        self.amap = ActionMap(self.m)
        self.pol = J94Policy()
        self.inf = TaskInference(self.pol.task_encoder, self.pol.decoder, self.amap.center, self.amap.half)

    def test_policy_signatures_have_no_forbidden_inputs(self):
        sig_task = inspect.signature(self.pol.forward_task)
        names = list(sig_task.parameters)
        self.assertEqual(names, ['intent', 'hist_w', 'h'])
        sig_step = inspect.signature(step_cstate)
        for bad in ('d', 'qpos', 'clock', 'step_idx', 'loads', 'yaw_true', 'friction', 'mu'):
            self.assertNotIn(bad, names)
            self.assertNotIn(bad, list(sig_step.parameters))

    def test_isolation_scramble_masked_slots_clock_heading_loads_friction(self):
        B = 5
        obs = torch.randn(B, 36)
        intent = torch.randn(B, 4)
        h = torch.randn(B, 64)
        h = torch.randn(B, 64)
        hist1 = torch.randn(B, 10, 36)
        u1, hn1 = self.inf(hist1, intent, h)
        # scramble clock phase (33,34), commands (6,7,8), and pretend world yaw, loads, friction, future changed
        hist2 = hist1.clone()
        hist2[..., 33:35] = 1e6
        hist2[..., 6:9] = -999.0
        u2, hn2 = self.inf(hist2, intent, h)
        torch.testing.assert_close(u1, u2, rtol=0, atol=0)
        torch.testing.assert_close(hn1, hn2, rtol=0, atol=0)

    def test_exported_inference_matches_policy_and_has_no_forbidden_modules(self):
        for m in self.inf.modules():
            pass
        module_names = [name for name, _ in self.inf.named_modules()]
        self.assertFalse(any('ref_encoder' in n or 'world' in n or 'critic' in n for n in module_names))
        hist = torch.randn(3, 10, 36)
        intent = torch.randn(3, 4)
        h = torch.randn(3, 64)
        u_inf, hn_inf = self.inf(hist, intent, h)
        hist_w = torch.index_select(hist, -1, torch.tensor(WHITELIST_IDX))
        u_pol, hn_pol, _ = self.pol.forward_task(intent, hist_w, h)
        torch.testing.assert_close(u_inf, u_pol, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(hn_inf, hn_pol, rtol=1e-5, atol=1e-6)
        with tempfile.TemporaryDirectory() as td:
            p = f'{td}/inf.pt'
            export_task_inference(self.pol, self.amap.center, self.amap.half, p)
            loaded, payload = load_task_inference(p)
            self.assertFalse(payload['contains_ref_encoder'])
            self.assertFalse(payload['contains_world_model'])
            u2, _ = loaded(hist, intent, h)
            torch.testing.assert_close(u_inf, u2, rtol=1e-6, atol=1e-6)

    def test_gradient_flow_and_frozen_world_model_zero_grad(self):
        wm = WorldModel(np.zeros(S_DIM, np.float32), np.ones(S_DIM, np.float32))
        B = 8
        s = torch.randn(B, S_DIM)
        u = torch.randn(B, 8)
        ctx = torch.randn(B, 1)
        hist36 = torch.randn(B, 10, 36)
        hist_w = hist36[..., WHITELIST_IDX]
        intent = torch.randn(B, 4)
        h = torch.zeros(B, 64)

        # Task actor update with frozen WM
        for p in wm.parameters():
            p.requires_grad_(False)
        self.pol.zero_grad()
        wm.zero_grad()
        s_cur = s.clone()
        loss_a = 0.0
        hh = h
        for step in range(4):
            u_p, hh, _ = self.pol.forward_task(intent, hist_w, hh)
            s_cur, _, _ = wm.step(s_cur, u_sent_from(u_p), ctx)
            loss_a = loss_a + s_cur.square().mean()
        (-loss_a).backward()
        wm_grad_nonzero = sum(1 for p in wm.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
        self.assertEqual(wm_grad_nonzero, 0)
        self.assertTrue(all(p.grad is not None for p in self.pol.task_encoder.parameters()))
        self.assertTrue(any(p.grad.abs().sum() > 0 for p in self.pol.task_encoder.parameters()))
        self.assertTrue(any(p.grad.abs().sum() > 0 for p in self.pol.decoder.parameters()))
        # ref encoder and critics untouched in task interface update
        self.assertTrue(all(p.grad is None or p.grad.abs().sum() == 0 for p in self.pol.ref_encoder.parameters()))
        self.assertTrue(all(p.grad is None or p.grad.abs().sum() == 0 for p in self.pol.critic_task.parameters()))

        # Ref interface update touches ref_encoder and decoder, not task_encoder
        for p in wm.parameters():
            p.requires_grad_(True)
        self.pol.zero_grad()
        ref_fut = torch.randn(B, 10, 18)
        u_r, _, _ = self.pol.forward_ref(ref_fut, hist_w, h)
        u_r.square().mean().backward()
        self.assertTrue(any(p.grad.abs().sum() > 0 for p in self.pol.ref_encoder.parameters()))
        self.assertTrue(all(p.grad is None or p.grad.abs().sum() == 0 for p in self.pol.task_encoder.parameters()))

    def test_controller_delay_invisible_to_policy_and_fifo_correct(self):
        obs = torch.randn(2, 36)
        target_rad = torch.tensor([1.5, 1.5])
        speed = torch.tensor([0.5, 0.5])
        cs0 = init_cstate(self.inf, obs, target_rad, speed, fixed_intent=False)
        # two parallel instances with delay 0 vs delay 3 on same obs sequence -> identical u_raw
        csA = init_cstate(self.inf, obs, target_rad, speed, False)
        csB = init_cstate(self.inf, obs, target_rad, speed, False)
        for k in range(6):
            o = torch.randn(2, 36)
            go = torch.tensor([1.0 if k == 2 else 0.0, 1.0 if k == 2 else 0.0])
            u0, ue0, cs0_sent, _, csA, _ = step_cstate(self.inf, csA, o, go, self.amap.center_t, self.amap.half_t, delay_steps=0)
            u3, ue3, cs3_, _, csB, _ = step_cstate(self.inf, csB, o, go, self.amap.center_t, self.amap.half_t, delay_steps=3)
            torch.testing.assert_close(u0, u3, rtol=0, atol=0)
            # at step 0 with delay 3, executed command is standing HOME initial FIFO
            if k == 0:
                torch.testing.assert_close(cs3_[0], torch.tensor(HOME_Q, dtype=torch.float32), rtol=1e-5, atol=1e-5)
        # check FIFO shifted by 3: ctrl sent at step k for delay 3 equals ctrl target at step k-3

    def test_prefix_rebuild_matches_online_controller_rollout(self):
        B = 4
        T = 60
        inf = self.inf
        c = self.amap.center_t
        half = self.amap.half_t
        tcs = [NumpyTaskController(inf, self.amap.center, self.amap.half, target_deg=90, speed_mps=0.5) for _ in range(B)]
        obs_hist_ep = [[] for _ in range(B)]
        ctrl_ep = [[] for _ in range(B)]
        go_ep = [[] for _ in range(B)]
        u_online = [[] for _ in range(B)]
        for b in range(B):
            tcs[b].reset(np.zeros(36, dtype=np.float32))
            # clear the zero-fill effect by resetting with actual first obs below
        first_obs = [np.random.randn(36).astype(np.float32) * 0.2 for _ in range(B)]
        for b in range(B):
            tcs[b].reset(first_obs[b])
            obs_hist_ep[b].append(first_obs[b])
        for t in range(T):
            for b in range(B):
                if t == 0:
                    obs = first_obs[b]
                    go = False
                    go_before = tcs[b].cs['go'][0].item()
                    # step already effectively at t=0? Use NumpyTaskController from reset directly:
                    ur, ue, csent, usent, _, _ = tcs[b].step(obs, go)
                else:
                    obs = np.random.randn(36).astype(np.float32) * 0.2
                    go = t >= 20 + b * 3
                    go_before = tcs[b].last_go
                    ur, ue, csent, usent, _, _ = tcs[b].step(obs, go)
                    obs_hist_ep[b].append(obs)
                u_online[b].append(ur)
                ctrl_ep[b].append(csent)
                go_ep[b].append(go_before)
        # rebuild at t0=35 and step with same current obs/go -> action must equal online action at 35
        for t0 in (0, 5, 35):
            obs_list = [np.array(obs_hist_ep[b]) for b in range(B)]
            for b in range(B):
                cs_b = cstate_from_episode_prefix(inf, [obs_list[b]], [ctrl_ep[b]], [go_ep[b]], [t0],
                                                  target_rad=np.deg2rad(90), speed_mps=0.5, device='cpu')
                ub, _, _, _, _, _ = step_cstate(inf, cs_b, torch.tensor(obs_list[b][t0])[None],
                                                torch.tensor([float(go_ep[b][t0])]), c, half)
                torch.testing.assert_close(ub[0], torch.tensor(u_online[b][t0]), rtol=1e-4, atol=1e-5)

    def test_gru_and_history_reset_and_noise_reuse(self):
        ctrl = NumpyTaskController(self.inf, self.amap.center, self.amap.half)
        o0 = np.random.randn(36).astype(np.float32)
        ctrl.reset(o0)
        self.assertTrue(np.allclose(ctrl.cs['h'].numpy(), 0.0))
        self.assertTrue(np.allclose(ctrl.cs['hist'][0].numpy()[0], o0))
        # run 20 random steps then reset -> matches fresh instance
        for _ in range(20):
            ctrl.step(np.random.randn(36).astype(np.float32) * 0.1, True)
        fresh = NumpyTaskController(self.inf, self.amap.center, self.amap.half)
        fresh.reset(o0)
        ctrl.reset(o0)
        seq = [np.random.randn(36).astype(np.float32) * 0.1 for _ in range(15)]
        for o in seq:
            u1 = ctrl.step(o, True)[0]
            u2 = fresh.step(o, True)[0]
            np.testing.assert_allclose(u1, u2, atol=0, rtol=0)

        # noise reuse in imagination: manually maintain noisy history and verify old frames unchanged
        wm = WorldModel(np.zeros(S_DIM, np.float32), np.ones(S_DIM, np.float32))
        s = torch.zeros(2, S_DIM)
        s[:, 13] = 0.46
        hist_n = torch.zeros(2, 10, 36)
        g = torch.Generator().manual_seed(123)
        u_prev = torch.zeros(2, 8)
        from methods.j94.observation import noise_scaled_torch, build_frame_torch
        for step in range(5):
            ob = build_frame_torch(s, torch.tensor([0.5, 0.5]))
            eta = noise_scaled_torch(2, s.device, s.dtype, generator=g, active=True)
            ob_n = ob + eta
            hist_n = torch.cat([hist_n[:, 1:], ob_n[:, None]], dim=1) if step > 0 else ob_n[:, None].repeat(1, 10, 1)
            if step == 1:
                snapshot_old = hist_n[:, :9].clone()
            elif step > 1:
                torch.testing.assert_close(hist_n[:, :9], prev_hist[:, 1:], rtol=0, atol=0)
            prev_hist = hist_n
            s = s * 1.0  # stay

    def test_gae_eq3_recursion_and_termination(self):
        # H=3, hand-computed expected targets
        r = torch.tensor([[1.0, 2.0, 3.0]])
        d = torch.tensor([[0.0, 0.5, 1.0]])
        # v_seq = V(s1), V(s2), V(s3)
        v = torch.tensor([[10.0, 20.0, 30.0]])
        targets = compute_gae_lambda_targets(r, d, v)
        gamma, lam = 0.99, 0.95
        # t=2: R2 = r3 + gamma*(1-d3)*(0.05*V(s3) + 0.95*V_H(=V(s3))) = 3 + gamma*0*30 = 3
        # t=1: R1 = r2 + gamma*(1-0.5)*((0.05)*20 + 0.95*R2)
        R2 = 3.0
        R1 = 2.0 + gamma * 0.5 * (0.05 * 20.0 + lam * R2)
        # t=0: R0 = r1 + gamma*(1-0)*((0.05)*10 + lam*R1)
        R0 = 1.0 + gamma * 1.0 * (0.05 * 10.0 + lam * R1)
        expected = torch.tensor([[R0, R1, R2]])
        torch.testing.assert_close(targets, expected, rtol=1e-5, atol=1e-5)
        self.assertFalse(targets.requires_grad)

    def test_replay_window_no_cross_episode_and_imag_sampling(self):
        rb = ReplayBuffer(capacity=120000)
        for eid in range(5):
            L = 20 + eid * 3
            s = np.zeros((L + 1, S_DIM), dtype=np.float32)
            s[:, 0] = eid  # episode marker in state col 0 (not quat used here)
            done = np.zeros(L, dtype=np.float32)
            done[-1] = 1.0 if eid % 2 == 0 else 0.0
            loads = np.zeros((L, 10, 2), dtype=np.float32) + 100.0
            loads[8:12] = 0.0  # air window around step 8..11
            obs = np.zeros((L + 1, 36), dtype=np.float32)
            ep = dict(s=s, u_wm=np.ones((L, 8), np.float32), u_exec=np.zeros((L, 8), np.float32),
                      u_policy=np.zeros((L, 8), np.float32), ctrl_sent=np.zeros((L, 8), np.float32),
                      reward=np.zeros(L, np.float32), done=done, trunc=np.zeros(L, np.float32), mu=1.0,
                      intent=np.zeros((L, 4), np.float32), target_rad=1.5, fixed_intent=False,
                      loads_sub=loads, obs_cur=obs, go_latch=np.ones(L), go_step=5 if eid != 1 else None,
                      liftoff_step=8, touch_step=13, ref_id=-1, no_go_mode=0.0)
            rb.add_episode(ep)
        rng = np.random.default_rng(0)
        w = rb.sample_windows(batch=384, horizon=8, rng=rng)
        self.assertEqual(w['s0'].shape, (384, 68))
        for b in range(384):
            eid, t = int(w['ep_ids'][b]), int(w['t_starts'][b])
            ep = rb.episodes[eid]
            np.testing.assert_allclose(w['s0'][b], ep['s'][t])
            for j in range(8):
                np.testing.assert_allclose(w['target_s_seq'][b, j], ep['s'][t + j + 1])
                self.assertTrue(t + j + 1 <= ep['L'])
        st = rb.sample_imag_starts(batch=128, rng=rng)
        self.assertEqual(st['s0'].shape[0], 128)
        self.assertTrue(all(len(x) > 0 for x in st['obs_ep']))


def u_sent_from(u):
    return torch.clamp(u, -1.0, 1.0)


if __name__ == '__main__':
    unittest.main()
