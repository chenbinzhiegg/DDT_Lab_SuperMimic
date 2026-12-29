import unittest

import mujoco
import numpy as np
import torch

from methods.j93 import Driver, H, Launch, collect, model, simulate
from methods.landing import score


class LaunchTest(unittest.TestCase):
    def test_training_and_replay_match_at_handoff(self):
        m = model(True)
        ref, wheels, terminal, _ = collect(m)
        self.assertEqual(ref.shape, (H+1,11))
        self.assertLessEqual(wheels.abs().max(),3.)
        self.assertFalse(terminal.any())
        policy = Launch(ref)
        x, u, _, _ = collect(m,policy)
        torch.testing.assert_close(x,ref)
        torch.testing.assert_close(u,wheels)
        _, poses, trace = simulate(m,'C',soft=True,blend=True,launch=Driver(policy))
        self.assertAlmostEqual(float(x[-1,0]),trace[710,4]*5,places=4)
        self.assertAlmostEqual(float(x[-1,9]),(poses[71,2]-.45)*10,places=4)
        self.assertTrue(score(trace,'C')['flight_ms']>250)

    def test_policy_can_change_takeoff(self):
        m = model(True)
        ref, wheels, _, _ = collect(m)
        policy = Launch(ref)
        with torch.no_grad():
            policy.decoder[-1].bias.fill_(.2)
        x,u,_,_ = collect(m,policy)
        self.assertGreater(float((wheels-u).abs().max()),.01)
        self.assertGreater(float((ref[-1,0]-x[-1,0]).abs()),.01)
        self.assertTrue(np.isfinite(x.numpy()).all())

    def test_anchor_reduces_common_speed_and_preserves_difference(self):
        m = model(True)
        ref = collect(m)[0]
        d = mujoco.MjData(m)
        measured = np.zeros(24)
        measured[6] = .27
        raw = np.zeros(8)
        adjusted = raw.copy()
        Driver()(42,d,measured,raw)
        Driver(reference=ref.numpy())(42,d,measured,adjusted)
        self.assertAlmostEqual(raw[7]-raw[3],adjusted[7]-adjusted[3])
        self.assertGreater(abs(raw[7]-adjusted[7]),1.)

    def test_braking_is_bounded_and_stops(self):
        m = model(True)
        d = mujoco.MjData(m)
        driver = Driver(brake=True)
        for t in (71,74,79,108,109):
            ctrl = np.full(8,29.)
            driver(t,d,None,ctrl)
            self.assertLessEqual(abs(ctrl).max(),30.)
            if t==109:
                self.assertTrue((ctrl==29.).all())
            else:
                self.assertNotEqual(ctrl[3],ctrl[7])

    def test_boost_at_final_launch_steps_only(self):
        d = mujoco.MjData(model(True))
        measured = np.zeros(24)
        measured[6] = .38
        for t in (50,51,52,53,54):
            c,diff = np.zeros(8),np.zeros(8)
            Driver(brake=True)(t,d,measured,c)
            Driver(boost=True)(t,d,measured,diff)
            self.assertAlmostEqual(c[3]-diff[3],float(t in (52,53)))
            self.assertLessEqual(abs(diff).max(),30.)
