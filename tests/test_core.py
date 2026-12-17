import unittest
import torch
from supermimic.core import Agent, Windows, improve, split, update
from supermimic.lesson import synthetic
from supermimic.__main__ import score


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.d = synthetic(8, 16)
        self.m = Agent(32)

    def test_reset(self):
        self.d["done"][:, 5] = True
        win = Windows(self.d, 4)
        self.assertFalse(any(2 <= start <= 5 for _, start in win.ids.tolist()))
        self.d["done"].fill_(True)
        with self.assertRaises(ValueError):
            Windows(self.d, 4)

    def test_split(self):
        train, val = split(self.d)
        self.assertEqual(len(train["s"]), 7)
        self.assertTrue(torch.equal(val["s"][0], self.d["s"][-1]))

    def test_gradient_through_time(self):
        s, a, _, _ = Windows(self.d, 4).sample(10, "cpu")
        a.requires_grad_()
        pred = self.m.rollout(s[:, 0], a)
        pred[:, -1, 0].sum().backward()
        self.assertGreater(a.grad[:, 0].abs().sum().item(), 0)
        torch.testing.assert_close(pred[..., 6:9].norm(dim=-1), torch.ones(10, 4))

    def test_frozen_world(self):
        m = self.m
        w = [p.clone() for p in m.world.parameters()]
        s = self.d["s"][:, 0]
        g = self.d["goal"][:, 0]
        before = m.act(s, g).detach()
        result = improve(m, s, g, 5, torch.optim.Adam(m.actor.parameters()),
                         torch.optim.Adam(m.critic.parameters()))
        self.assertGreater(result["actor_grad"], 0)
        self.assertFalse(torch.equal(before, m.act(s, g)))
        for old, new in zip(w, m.world.parameters()):
            self.assertTrue(torch.equal(old, new))

    def test_fit(self):
        m = self.m
        opt = torch.optim.Adam(m.world.parameters(), lr=.003)
        s, a, y, _ = Windows(self.d, 3).sample(64, "cpu")
        def loss():
            return ((m.rollout(s[:, 0], a)-y)/m.scale).square().mean()
        old = loss().item()
        for _ in range(40):
            update(loss(), m.world, opt)
        self.assertLess(loss().item(), old)

    def test_timeout_exclusion(self):
        self.d["term"] = torch.zeros_like(self.d["done"])
        self.d["done"][:, 0] = True
        self.d["next"][:, 0] = 1e9
        self.assertLess(score(self.d)["vx_mae"], 2)
        self.assertEqual(score(self.d)["term_per_1000"], 0)

class AdapterTests(unittest.TestCase):
    def test_joint_order_and_sampling(self):
        from types import SimpleNamespace as NS
        from supermimic.lab import Lab
        lab = Lab.__new__(Lab)
        xyz = torch.zeros(2, 3)
        q = torch.arange(8.).repeat(2, 1)
        lab.ids = list(reversed(range(8)))
        lab.robot = NS(data=NS(root_pos_w=xyz, root_lin_vel_b=xyz, root_ang_vel_b=xyz,
                                projected_gravity_b=xyz, joint_pos=q, joint_vel=q))
        lab.base = NS(scene=NS(env_origins=xyz),
                      command_manager=NS(get_command=lambda name: xyz))
        self.assertEqual(lab.state()[0, 10:16].tolist(), [7, 6, 5, 3, 2, 1])
        self.assertEqual(lab.state()[0, 22:].tolist(), [4, 0])
        def step(a):
            q.add_(1)
            return {"policy": xyz}, None, torch.tensor([False, True]), torch.zeros(2).bool(), {}
        lab.env = NS(step=step)
        d = lab.collect(Agent(16), 3, 0)
        self.assertEqual(d["s"].shape, (2, 3, 24))
        self.assertEqual(d["s"][0, :, 10].tolist(), [7, 8, 9])
        self.assertEqual(d["next"][0, :, 10].tolist(), [8, 9, 10])
        self.assertTrue(d["done"][1].all())
