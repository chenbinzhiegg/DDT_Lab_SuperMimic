import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from supermimic.__main__ import save
from supermimic.lesson import synthetic
from supermimic.protocol import REFERENCE, load_reference, resolve, validate
from supermimic.track import measure


class ProtocolTests(unittest.TestCase):
    def test_references(self):
        for name, n in (("s", 600), ("eight", 900), ("spin", 500)):
            self.assertEqual(
                len(load_reference(REFERENCE.parent / f"d1h_{name}_reference.csv")),
                n + 1,
            )

    def test_invalid_samples(self):
        d = synthetic(2, 8)
        validate(d)
        d["s"][0, 0, 1] = float("nan")
        with self.assertRaises(ValueError):
            validate(d)

    def test_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.pt"
            save({}, path, "isaac-legacy")
            args = SimpleNamespace(
                data=None,
                resume=path,
                mode="play",
                backend="isaac",
                legacy_flat=False,
                trust_old=False,
            )
            with self.assertRaises(ValueError):
                resolve(args)
            args.legacy_flat = True
            self.assertEqual(resolve(args), "isaac-legacy")
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                resolve(args)

    def test_first_episode_only(self):
        d = synthetic(2, 3)
        d["done"][0, 1] = True
        poses = torch.zeros(2, 4, 3)
        poses[0, 2:, 0] = 123
        with tempfile.TemporaryDirectory() as tmp:
            out = measure(Path(tmp), torch.zeros(4, 6), poses, d)
        self.assertEqual(out["completion"], 0.5)
        self.assertEqual(out["valid_steps"], 4)
        self.assertEqual(out["path_mae_m"], 0)


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from supermimic.mj import asset

            from supermimic.protocol import fingerprint
            import json

            meta = REFERENCE.parents[1] / "references/hurdle.json"
            if fingerprint(asset()) != json.loads(meta.read_text())["urdf"]:
                raise unittest.SkipTest("旧示范须使用与 Mac 相同的 URDF")
        except (FileNotFoundError, ModuleNotFoundError) as e:
            raise unittest.SkipTest(str(e))

    def test_obstacles(self):
        from supermimic.course import HEIGHT, simulate

        for task, h in HEIGHT.items():
            with self.subTest(task=task):
                stats, q, r = simulate(task, h)
                self.assertEqual(q.shape, (326, 15))
                self.assertEqual(len(r), 3250)
                self.assertTrue(stats["passed"], stats)
                self.assertLess(stats["peak_leg_rad_s"], 20)
                if task == "hurdle":
                    self.assertEqual(stats["touched"], ["floor"])

    def test_replay_controls(self):
        from supermimic.course import geometry
        from supermimic.mj import build, mj, np, reset

        path = REFERENCE.parents[1] / "references/hurdle.npz"
        with np.load(path) as f:
            m = build(obstacles=geometry("hurdle", 0.12))
            d = mj.MjData(m)
            reset(m, d)
            # Mac 与 Linux 浮点误差在开环平衡系统中会放大，逐步验证所有原始转移。
            for i, a in enumerate(f["control"]):
                s = f["state"][i]
                d.qpos[:] = f["qpos"][i]
                mj.mj_forward(m, d)
                d.qvel[:3] = d.xmat[1].reshape(3, 3) @ s[:3]
                d.qvel[3:6] = s[3:6]
                d.qvel[6:] = s[[16, 17, 18, 22, 19, 20, 21, 23]]
                d.ctrl[:] = a
                mj.mj_step(m, d, nstep=10)
                mj.mj_forward(m, d)
                np.testing.assert_allclose(d.qpos, f["qpos"][i+1], rtol=0, atol=1e-7)

    def test_local_open_loop(self):
        from supermimic.course import geometry, simulate
        from supermimic.mj import build, mj, np, reset

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "local"
            simulate("hurdle", .12, folder)
            m = build(obstacles=geometry("hurdle", .12))
            d = mj.MjData(m)
            reset(m, d)
            with np.load(folder/"reference.npz") as f:
                for a in f["control"]:
                    d.ctrl[:] = a
                    mj.mj_step(m, d, nstep=10)
                    mj.mj_forward(m, d)
                np.testing.assert_allclose(d.qpos, f["qpos"][-1], atol=1e-4)

    def test_feedback(self):
        from supermimic.core import Agent
        from supermimic.mj import MacLab

        args = SimpleNamespace(
            seed=42,
            envs=1,
            ref=load_reference(REFERENCE),
            controller="feedback",
            guidance=True,
        )
        lab = MacLab(args)
        d = lab.collect(Agent(16), 600, 0)
        self.assertFalse(d["done"].any())
        self.assertLess(abs(lab.poses[-1][0] - args.ref[-1, 3]), 0.05)
