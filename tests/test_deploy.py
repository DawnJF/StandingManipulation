"""真机接口/状态估计的最小回归：不需要真机或 unitree_sdk2py。"""

import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from g1_wbc.command.streams import ArrayStream, CommandFrame, StartupApproach
from g1_wbc.control.controller import WbcController
from g1_wbc.deploy.hardware import (
    G1_JOINT_ORDER,
    LowCmd,
    LowState,
    RobotInterface,
    model_to_hw_index,
)
from g1_wbc.deploy.plant import G1Plant
from g1_wbc.model import RobotModel
from g1_wbc.pipeline import make_posture, make_reference
from g1_wbc.runner import RealtimeRunner


class MockInterface(RobotInterface):
    def __init__(self, low):
        self.low = low
        self.written = []
        self._connected = False

    def connect(self):
        self._connected = True

    def latest(self):
        self.low.stamp = time.perf_counter()
        return self.low

    def write(self, cmd: LowCmd):
        self.written.append(cmd)

    def close(self):
        self._connected = False


def _low_from_robot(robot, q=None, dq=None):
    q = (
        robot.data.qpos[robot.body_qpos_adr].copy()
        if q is None
        else np.asarray(q, float)
    )
    return LowState(
        stamp=time.perf_counter(),
        q=q,
        dq=np.zeros(29) if dq is None else np.asarray(dq, float),
        tau_est=np.zeros(29),
        quat=robot.data.qpos[3:7].copy(),
        gyro=np.zeros(3),
        acc=np.array([0.0, 0.0, 9.81]),
        temperature=np.full(29, 30.0),
        tick=0,
    )


class HardwareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel(settle_time=0.2)

    def test_joint_order_matches_model(self):
        idx = model_to_hw_index(self.robot.body_joint_names)
        np.testing.assert_array_equal(idx, np.arange(29))
        self.assertEqual(self.robot.body_joint_names, G1_JOINT_ORDER)

    def test_fixed_foot_estimator_recovers_standing_pose(self):
        low = _low_from_robot(self.robot)
        plant = G1Plant(self.robot, MockInterface(low), control_hz=250)
        plant.reset()
        state = plant.state()
        # 世界系基准是标称站姿常量（仿真与真机共用），估计器只从关节 + IMU
        # 反解浮基：站姿下应与标称脚位/骨盆一致。
        np.testing.assert_allclose(state.base_pos, self.robot.home_base[:3], atol=5e-3)
        for key, (pos, _quat) in plant.foot_poses().items():
            ref = self.robot.foot_anchor[f"{key}_foot"][0]
            np.testing.assert_allclose(pos, ref, atol=5e-3)
        self.assertEqual(state.source, "fixed_foot")
        # 同一状态重复更新不应漂移
        again = plant.state()
        np.testing.assert_allclose(again.base_pos, state.base_pos, atol=1e-4)

    def test_fixed_foot_estimator_keeps_feet_pinned(self):
        low = _low_from_robot(self.robot)
        plant = G1Plant(self.robot, MockInterface(low), control_hz=250)
        plant.reset()
        anchor = {k: v[0].copy() for k, v in plant.foot_poses().items()}
        q = low.q.copy()
        for side in (0, 6):
            q[side + 0] -= 0.15  # hip pitch
            q[side + 3] += 0.30  # knee
            q[side + 4] -= 0.15  # ankle pitch
        low.q = q
        plant.state()
        for key, (pos, _quat) in plant.foot_poses().items():
            drift = np.linalg.norm(pos - anchor[key])
            self.assertLess(drift, 5e-3, (key, drift))

    def test_sim_plant_state_has_no_base_truth(self):
        """仿真 plant 的 state() 也不能暴露骨盆真值：只喂关节 + IMU。"""
        from g1_wbc.plant import MujocoPlant

        import mujoco

        plant = MujocoPlant(self.robot)
        plant.reset()
        before = plant.state()
        qpos = self.robot.data.qpos.copy()
        try:
            self.robot.data.qpos[:3] += np.array([0.05, -0.03, 0.04])
            after = plant.state()
            # 关节与 IMU 没变，固定双脚假设下骨盆估计不应跟着“真值”跳
            np.testing.assert_allclose(after.base_pos, before.base_pos, atol=1e-6)
            self.assertEqual(after.source, "fixed_foot")
        finally:
            self.robot.data.qpos[:] = qpos
            mujoco.mj_forward(self.robot.model, self.robot.data)

    def test_g1_plant_clips_and_faults_on_timeout(self):
        low = _low_from_robot(self.robot)
        iface = MockInterface(low)
        plant = G1Plant(self.robot, iface, control_hz=250)
        plant.reset()
        plant.enable()
        plant.apply(np.full(29, 500.0))
        cmd = iface.written[-1]
        lim = (
            np.abs(self.robot.model.actuator_forcerange[self.robot.body_act_ids, 0])
            * 0.95
        )
        self.assertTrue(np.all(np.abs(cmd.tau) <= lim + 1e-6))
        self.assertGreater(np.max(np.abs(cmd.tau)), 0.0)

        low.stamp = time.perf_counter() - 1.0  # 数据过期
        plant.apply(np.zeros(29))
        np.testing.assert_allclose(iface.written[-1].tau, 0.0)
        self.assertEqual(plant.safety.reason, "lowstate_timeout")

    def test_g1_plant_pure_position_output(self):
        """纯位控：LowCmd 的 tau 必须为 0，力矩折进位置目标。"""
        from g1_wbc.control.servo import for_robot

        low = _low_from_robot(self.robot)
        iface = MockInterface(low)
        servo = for_robot(self.robot, mode="fold", kd="model")
        plant = G1Plant(self.robot, iface, control_hz=250, servo=servo)
        plant.reset()
        plant.enable()
        tau = np.zeros(29)
        tau[3] = 20.0  # left knee
        plant.apply(tau)
        cmd = iface.written[-1]
        np.testing.assert_allclose(cmd.tau, 0.0)
        np.testing.assert_allclose(cmd.kp, servo.kp)
        np.testing.assert_allclose(cmd.kd, servo.kd)
        np.testing.assert_allclose(cmd.q - low.q, 0.95 * tau / servo.kp,
                                   atol=1e-9)

    def test_g1_plant_fold_cancels_damping(self):
        """反解 kd*dq：伺服实际出力 kp*(q_des-q)-kd*dq 必须等于下发力矩。"""
        from g1_wbc.control.servo import for_robot

        dq = np.zeros(29)
        dq[3] = 2.0
        low = _low_from_robot(self.robot, dq=dq)
        iface = MockInterface(low)
        servo = for_robot(self.robot, mode="fold", kd="model")
        plant = G1Plant(self.robot, iface, control_hz=250, servo=servo)
        plant.reset()
        plant.enable()
        tau = np.zeros(29)
        tau[3] = 20.0
        plant.apply(tau)
        cmd = iface.written[-1]
        np.testing.assert_allclose(cmd.tau, 0.0)
        force = cmd.kp * (cmd.q - low.q) + cmd.kd * (cmd.dq - low.dq)
        np.testing.assert_allclose(force, 0.95 * tau, atol=1e-6)

    def test_g1_runner_runs_with_mock_interface(self):
        """仿真↔真机替换的最小闭环：同一份 runner/参考/控制器，plant 换成真机。"""
        low = _low_from_robot(self.robot)
        iface = MockInterface(low)
        plant = G1Plant(self.robot, iface, control_hz=250)
        plant.reset()
        state = plant.state()
        hands = plant.hand_poses()
        lp = hands["left_hand"][0]
        lq = hands["left_hand"][1]
        rp = hands["right_hand"][0]
        rq = hands["right_hand"][1]
        stream = ArrayStream(
            [0.0, 0.2],
            np.stack([lp, lp]),
            np.stack([lq, lq]),
            np.stack([rp, rp]),
            np.stack([rq, rq]),
            base_z=np.full(2, state.base_pos[2]),
        )
        posture = make_posture(self.robot, state=state, polygon=plant.support_polygon())
        controller = WbcController(self.robot, self.robot.q_target, control_every=1)
        runner = RealtimeRunner(
            stream, make_reference(20.0), posture, controller, plant, log_every=1
        )
        self.assertTrue(plant.enable())
        res = runner.run(duration=0.2)
        self.assertGreater(len(iface.written), 40)
        self.assertGreater(len(res.log["t"]), 40)
        self.assertFalse(np.any(np.isnan(res.log["tau"])))
        self.assertGreater(np.max(np.abs(res.log["tau"])), 0.0)


class RecordingSpeedTest(unittest.TestCase):
    def test_slow_playback_scales_both_approach_and_recording(self):
        from g1_wbc.deploy.worker import DeploymentStream

        origin = np.zeros(3)
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        initial = CommandFrame(0.0, origin, quat, origin, quat, base_z=0.8)
        positions = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        rotations = np.tile(quat, (3, 1))
        recording = ArrayStream([0.0, 1.0, 2.0], positions, rotations, positions, rotations)
        approach = StartupApproach(recording, origin, quat, origin, quat, 0.8,
                                   approach_s=2.0, hold_s=0.6)
        stream = DeploymentStream(initial, approach, recording_speed=0.2)
        np.testing.assert_array_equal(stream.update(1.0).left_pos, origin)
        stream.enabled = True
        stream.update(2.0)
        np.testing.assert_allclose(stream.update(7.0).left_pos, [0.5, 0.0, 0.0])
        self.assertEqual(stream.update(14.0).seq, -1)
        self.assertEqual(stream.update(15.1).seq, 0)
        self.assertEqual(stream.update(19.9).seq, 0)
        self.assertEqual(stream.update(20.1).seq, 1)
        self.assertEqual(stream.update(25.1).seq, 2)
        self.assertTrue(stream.hold)
        self.assertEqual(stream.update(26.0).t, 26.0)
        self.assertEqual(stream.frame.seq, 2)


class ServoDefaultsTest(unittest.TestCase):
    """位置输出默认值：kd 必须等于 WBC 假设的阻尼，lead 必须是半拍。"""

    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel(leg_gain_scale=3.0)

    def _session(self, **settings_overrides):
        from g1_wbc.deploy.dds import DdsProfile
        from g1_wbc.deploy.run import DdsSession
        from g1_wbc.deploy.settings import read_settings
        from g1_wbc.deploy.worker import Sources

        with patch("g1_wbc.deploy.dds.socket.if_nameindex", return_value=[(1, "lo")]):
            profile = DdsProfile("sim", "lo", 0)
        return DdsSession(profile, read_settings(servo="lead", **settings_overrides), self.robot,
                          None, None, Mock(), Sources("hold"))

    def test_fold_uses_wbc_damping_and_half_tick_lead(self):
        session = self._session()
        self.assertEqual(session.settings.servo_kd, "fixed")
        np.testing.assert_allclose(session.servo.lead_s, 0.5 / session.settings.hz)
        np.testing.assert_allclose(
            session.servo.kd, np.asarray(session.settings.wbc_kd)[session.order])

    def test_prepare_sends_stand_gains_in_position_mode(self):
        from g1_wbc.deploy.run import Stage

        session = self._session()
        low = _low_from_robot(self.robot)
        session.iface = MockInterface(low)
        session.iface.invalid_reason = None
        session.stage = Stage.PREPARE
        session.start_q = low.q.copy()
        session.tick(set())
        cmd = session.iface.written[-1]
        np.testing.assert_array_equal(cmd.tau, np.zeros(29))
        np.testing.assert_array_equal(cmd.kp, session.kp)
        np.testing.assert_array_equal(cmd.kd, session.kd)

    def test_default_servo_uses_calculated_gains_even_with_manual_values(self):
        baseline = self._session()
        session = self._session(manual_servo_kp=[100.0] * 29, manual_servo_kd=[3.0] * 29)
        np.testing.assert_array_equal(session.servo.kp, baseline.servo.kp)
        np.testing.assert_array_equal(session.servo.kd, baseline.servo.kd)

    def test_manual_servo_gains_reach_dds_commands(self):
        kp = np.linspace(100.0, 240.0, 29)
        kd = np.linspace(0.0, 2.8, 29)
        session = self._session(manual_servo_gains=True, manual_servo_kp=kp.tolist(),
                                manual_servo_kd=kd.tolist(), servo_kd_scale=2.0)
        low = _low_from_robot(self.robot)
        cmd = LowCmd.zeros()
        for alpha in (0.0, 0.5, 1.0):
            with self.subTest(alpha=alpha):
                folded = session.fold(cmd, low, alpha)
                np.testing.assert_allclose(folded.kp, (1.0 - alpha) * session.kp + alpha * kp[session.order])
                np.testing.assert_allclose(folded.kd, (1.0 - alpha) * session.kd + alpha * kd[session.order])

    def test_timeout_reports_recent_loop_gap_shorter_than_timeout(self):
        from g1_wbc.deploy.run import Stage
        from g1_wbc.deploy.worker import Solution

        session = self._session()
        session.iface = MockInterface(_low_from_robot(self.robot))
        session.iface.invalid_reason = None
        session.stage = Stage.ACTIVE
        now = time.perf_counter()
        session.last_tick_at = now - 0.0248
        session.solution = Solution(np.zeros(29), now - 0.05, now - 0.031, 0.0063, 0, {})
        with (patch("g1_wbc.deploy.run.put_latest"),
              patch("g1_wbc.deploy.run.take_latest", return_value=None),
              patch("g1_wbc.deploy.run.time.perf_counter", side_effect=[now, now])):
            # The module's time object is shared with MockInterface.latest().
            session.iface.latest = Mock(return_value=session.iface.low)
            with self.assertRaisesRegex(RuntimeError, "近期主循环曾间隔 24.8 ms"):
                session.tick(set())

    def test_fold_offset_stays_within_torque_budget(self):
        from g1_wbc.control.servo import for_robot

        servo = for_robot(self.robot, mode="fold", kd="fixed")
        kp, kd = servo.kp, servo.kd
        tau_max = np.abs(self.robot.model.actuator_forcerange[
            self.robot.body_act_ids, 0]) * 0.95
        dq = np.full(29, 5.0)
        offset = (tau_max + kd * dq) / kp
        # 满力矩偏差 0.12 rad；fixed kd 下腿/腰再加 ≤ 0.025 rad。
        self.assertTrue(np.all(offset[:15] <= 0.12 + 0.03))
        self.assertTrue(np.all(offset <= 0.20))
        # model kd 会把同一速度的位置偏差放大一个量级（hip 约 0.25 rad）。
        model = for_robot(self.robot, mode="fold", kd="model")
        model_offset = (tau_max + model.kd * dq) / model.kp
        self.assertGreater(model.kd[0] / kd[0], 10.0)
        self.assertGreater(model_offset[0], 0.30)
        self.assertLess(offset[0], 0.15)


if __name__ == "__main__":
    unittest.main()
