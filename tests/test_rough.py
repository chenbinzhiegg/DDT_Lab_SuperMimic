import unittest

import torch


class RoughTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mujoco
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))

    def test_initial_and_mirror(self):
        from supermimic.rough import Actor
        actor = Actor()
        x = torch.randn(16,4)
        torch.testing.assert_close(actor(x),torch.zeros(16,1))
        with torch.no_grad():
            actor.net[2].weight.normal_()
        torch.testing.assert_close(actor(x),-actor(-x))

    def test_through_frozen_world(self):
        from supermimic.rough import Actor, mlp, rollout
        torch.manual_seed(42)
        world = mlp(5,64,4).requires_grad_(False)
        actor = Actor()
        b = torch.randn(16,10,9)
        x, _ = rollout(world,b,actor)
        self.assertEqual(x.shape,(16,8,4))
        x[:,-1,0].square().mean().backward()
        self.assertGreater(actor.net[2].weight.grad.abs().sum(),0)
        self.assertTrue(all(p.grad is None for p in world.parameters()))

    def test_handwritten_feedback_removed(self):
        import numpy as np
        from supermimic.challenge import rough_control
        state = np.zeros(24)
        state[7] = -.12
        a = rough_control(2.,state,"rough",0.,0.,lambda _:0.)
        np.testing.assert_allclose(a[:4],a[4:]*[-1,1,1,1])
        b = rough_control(2.,state,"rough",0.,0.,lambda _:1.)
        np.testing.assert_allclose(b-a,[0,.09,-.18,0,0,-.09,.18,0])
