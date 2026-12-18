import unittest
from unittest.mock import patch

import numpy as np
import torch


class SkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mujoco
        except ModuleNotFoundError as e:
            raise unittest.SkipTest(str(e))

    def test_six_outputs_and_zero_error(self):
        from supermimic.skills import Tracker, context
        actor = Tracker()
        torch.nn.init.normal_(actor.feedback[-1].weight)
        ctx = context(torch.randn(3, 11, 24))
        self.assertEqual(ctx.shape, (3, 10, 48))
        nominal = actor.inverse(ctx)
        self.assertEqual(nominal.shape, (3, 10, 6))
        torch.testing.assert_close(actor(torch.zeros(3, 10, 24), ctx), nominal)
        delta = actor(torch.randn(3, 10, 24), ctx) - nominal
        self.assertLessEqual(delta.abs().max().item(), .060001)
        self.assertTrue((delta.abs().sum((0, 1)) > 0).all())

    def test_final_error_gradient(self):
        from supermimic.skills import Tracker, World, rollout
        actor, world = Tracker(), World().requires_grad_(False)
        states, _ = rollout(world, torch.randn(4, 10, 102), 8, actor)
        states[:, -1].square().mean().backward()
        self.assertGreater(actor.feedback[-1].weight.grad.norm(), 0)
        self.assertTrue(all(p.grad is None for p in world.parameters()))

    def test_no_leg_fallback(self):
        from supermimic.challenge import EGG, HOME, LEGS, asset, fingerprint, simulate
        try:
            if fingerprint(asset()) != EGG:
                self.skipTest("需要 EGG URDF")
        except FileNotFoundError as e:
            self.skipTest(str(e))
        calls = []
        def legs(i, state):
            calls.append(i)
            return np.array(HOME[LEGS])
        with patch("supermimic.challenge.active", side_effect=AssertionError), \
             patch("supermimic.challenge.control", side_effect=AssertionError):
            result = simulate("duck", .41, legs=legs)
        self.assertEqual(calls, list(range(325)))
        self.assertFalse(result["passed"])
