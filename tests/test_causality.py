"""因果性回归：前缀相同、未来不同的指令流，在分叉前的日志必须完全一致。"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from g1_wbc.command.streams import ArrayBuilder, StartupApproach
from g1_wbc.control.controller import Controller
from g1_wbc.model import RobotModel
from g1_wbc.command.pico import PicoJsonStream, PicoRetarget
from g1_wbc.pipeline import make_posture
from g1_wbc.plant import MujocoPlant
from g1_wbc.control.reference import CausalHandReference
from g1_wbc.runner import RealtimeRunner


class _ZeroController(Controller):
    def reset(self, state):
        self.status = "ok"
        self.solve_time = 0.0

    def step(self, t, hands, posture, state):
        return None


def _stream(turn):
    """同一前缀，t>1.0 s 后分别向 +y / -y 分叉。"""
    times = np.arange(0.0, 3.0, 0.02)
    b = ArrayBuilder()
    q = np.array([1.0, 0.0, 0.0, 0.0])
    for t in times:
        phase = 0.10 * np.sin(2.0 * np.pi * t / 1.5)
        if t > 1.0:
            phase += turn * 0.35 * (t - 1.0)
        p = np.array([0.30, 0.22 + phase, 0.90])
        pr = np.array([0.30, -0.22 - phase, 0.90])
        b.add(t, (p, q), (pr, q), base_z=None, torso_pitch=None)
    return b.build()


def _run(stream):
    robot = RobotModel(settle_time=0.5)
    plant = MujocoPlant(robot)
    runner = RealtimeRunner(
        stream, CausalHandReference(omega=40.0), make_posture(robot),
        _ZeroController(), plant, log_every=1)
    return runner.run(duration=1.0)


class CausalityTest(unittest.TestCase):
    def test_divergent_future_does_not_leak(self):
        a = _run(_stream(+1.0))
        b = _run(_stream(-1.0))
        self.assertEqual(a.steps, b.steps)
        for key in a.log:
            va, vb = a.log[key], b.log[key]
            if va.dtype.kind in "USO":
                self.assertTrue(np.array_equal(va, vb), key)
            else:
                self.assertTrue(np.array_equal(va, vb),
                                f"{key} 在分叉前出现差异")
        np.testing.assert_allclose(a.log["hand_pos"], b.log["hand_pos"],
                                   rtol=0.0, atol=0.0)

    def test_stream_never_returns_future_frame(self):
        s = _stream(+1.0)
        for t in np.linspace(0.0, 2.5, 37):
            frame = s.update(float(t))
            self.assertLessEqual(frame.t, float(t) + 1e-12)

    def test_pico_stream_never_returns_future_frame(self):
        from g1_wbc import config
        robot = RobotModel(settle_time=0.5)
        s = PicoJsonStream(config.PICO_JSON, PicoRetarget.from_robot(robot))
        for t in (0.0, 0.001, 0.02, 1.0, 43.217, 87.7):
            frame = s.update(float(t))
            self.assertLessEqual(frame.t, float(t) + 1e-9)

    def test_startup_uses_only_first_frame(self):
        p0 = np.array([0.20, 0.20, 0.75])
        q0 = np.array([1.0, 0.0, 0.0, 0.0])
        a = StartupApproach(_stream(+1.0), p0, q0, p0 * [1, -1, 1], q0,
                            base_z=0.77, approach_s=0.5, hold_s=0.2)
        b = StartupApproach(_stream(-1.0), p0, q0, p0 * [1, -1, 1], q0,
                            base_z=0.77, approach_s=0.5, hold_s=0.2)
        for t in np.linspace(0.0, 0.7, 29):
            fa, fb = a.update(float(t)), b.update(float(t))
            np.testing.assert_array_equal(fa.left_pos, fb.left_pos)
            np.testing.assert_array_equal(fa.left_quat, fb.left_quat)


if __name__ == "__main__":
    unittest.main()
