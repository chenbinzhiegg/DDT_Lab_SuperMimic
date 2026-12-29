import unittest
import numpy as np
import torch

from methods.landing import model,score,simulate
from methods.j92 import Actor


class LandingTest(unittest.TestCase):
    def setUp(self):
        self.trace = np.zeros((1500,8))
        self.trace[:,:2] = 120
        self.trace[550:730,:2] = 0
        self.trace[:,2] = .44
        self.trace[:,5] = 1
        self.trace[745:775,6] = -.2

    def test_force_threshold_and_single_wheel(self):
        self.assertTrue(score(self.trace,'A')['passed'])
        self.trace[780:800,0] = 4.9
        result = score(self.trace,'A')
        self.assertEqual(result['gap_ms'],40)
        self.assertEqual(result['bounce_ms'],0)
        self.assertFalse(result['passed'])

    def test_not_jumping_is_failure(self):
        self.trace[:,:2] = 120
        self.assertFalse(score(self.trace,'A')['passed'])

    def test_turn_is_separate(self):
        self.assertFalse(score(self.trace,'C')['passed'])
        self.trace[550:730,4] = np.linspace(0,np.pi/2,180)
        self.trace[730:,4] = np.pi/2
        self.assertTrue(score(self.trace,'C')['passed'])
        self.trace[790:820,:2] = 0
        self.assertFalse(score(self.trace,'C')['passed'])

    def test_no_scripted_flexion(self):
        a = Actor()
        self.assertEqual(a(torch.randn(10,12),0).item(),0.)

    def test_no_leak_of_soft_gains(self):
        m = model(True)
        before = simulate(m,'A')[0]
        simulate(m,'A',soft=True)
        self.assertEqual(before,simulate(m,'A')[0])
        self.assertGreater(before['bounce_ms'],200)
