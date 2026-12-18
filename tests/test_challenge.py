import unittest

from supermimic.protocol import fingerprint


class ChallengeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from supermimic.challenge import EGG, asset
            if fingerprint(asset()) != EGG:
                raise unittest.SkipTest("四项挑战需要 EGG URDF")
        except (FileNotFoundError, ModuleNotFoundError) as exc:
            raise unittest.SkipTest(str(exc))

    def test_profile(self):
        from supermimic.mj import build, np
        m = build(egg=True)
        np.testing.assert_allclose(m.actuator_gainprm[:,0], [600,400,400,.6]*2)
        np.testing.assert_allclose(m.jnt_actfrcrange[1:,1], [80,80,80,20]*2)
        np.testing.assert_allclose(m.dof_damping[6:], 0)

    def test_active(self):
        from supermimic.challenge import HEIGHT, simulate
        for task, h in HEIGHT.items():
            with self.subTest(task=task):
                r = simulate(task,h)
                self.assertTrue(r["passed"], r)
                self.assertGreater(min(r["joint_range_deg"]), 4)

    def test_rough_feedback(self):
        from supermimic.challenge import active, PARAMS, np
        s = np.zeros(24)
        s[7] = -.08
        a = active(2.,s,"rough",0.,0.,PARAMS["rough"])
        self.assertLess(a[2],a[6])

    def test_strike_is_failure(self):
        from supermimic.challenge import simulate
        r = simulate("duck",.38)
        self.assertIn("strike",r["failures"])
        self.assertFalse(r["passed"])
