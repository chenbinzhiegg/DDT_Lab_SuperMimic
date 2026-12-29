import unittest

import numpy as np
import torch

from methods.jump90 import H, Policy, gae, metrics, pack, sample, step
from supermimic.core import mlp


class JumpTests(unittest.TestCase):
    def test_gae_terminal(self):
        r = torch.tensor([[1.], [2.]])
        g = torch.tensor([[.99], [0.]])
        v = torch.tensor([[0.], [4.], [100.]])
        torch.testing.assert_close(gae(r,g,v),torch.tensor([1+.99*(.05*4+.95*2),2.]))

    def test_episode_boundaries(self):
        rows = [(torch.full((n+1,26),float(n)),torch.zeros(n,8),torch.zeros(n),[float(n)])
                for n in [H,H+20]]
        hist, t, ctx, _, _, x = sample(pack(rows),64,H)
        self.assertTrue((t+H <= ctx[:,0]).all())
        self.assertTrue((hist[:,:,0] == ctx).all())
        self.assertTrue((x[:,:,0] == ctx).all())

    def test_gradient_through_frozen_dynamics(self):
        actor = Policy()
        world = mlp(61,32,27).requires_grad_(False)
        ref = torch.randn(3,26)
        hist = torch.randn(2,10,26)
        u = actor(hist,hist)
        x, _ = step(world,hist[:,-1],u,torch.ones(2,1),ref,torch.zeros(2,dtype=torch.long))
        x.sum().backward()
        self.assertGreater(actor.decoder[-1].weight.grad.norm().item(),0)
        self.assertTrue(all(p.grad is None for p in world.parameters()))

    def test_pre_rotation_is_not_flight(self):
        t = np.arange(1500)*.002
        yaw = np.deg2rad(30*np.clip(t,0,1)+60*np.clip((t-1.1)/.3,0,1))
        trace = np.stack([yaw,(t<=1.1)|(t>=1.4),np.ones_like(t),
                          .45*np.ones_like(t),np.zeros_like(t)],1)
        score = metrics(trace,True)
        self.assertAlmostEqual(score['air_deg'],60)
        self.assertFalse(score['success'])
