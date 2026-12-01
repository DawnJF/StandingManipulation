"""场景上下文：机器人、关键帧目标、支撑多边形与相机。

`Scene` 只负责“数据与模型”，不包含任何控制逻辑。PICO 场景不走这里，
而是直接用 `command.pico.PicoJsonStream`。
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import config
from .command.streams import ArrayBuilder, StartupApproach
from .model import RobotModel
from .definitions import get_scenario
from .trajectory import BimanualTrajectory
from .utils import polygon_centroid


class Scene:
    def __init__(self, scenario):
        self.spec = (get_scenario(scenario) if isinstance(scenario, str)
                     else scenario)
        self.robot = RobotModel(
            leg_gain_scale=self.spec.leg_stiffness_scale)
        self.traj = BimanualTrajectory(self.robot, self.spec)
        self.support_poly = self.robot.support_polygon()
        self.com_target = polygon_centroid(self.support_poly) + np.array(
            [config.COM_BIAS_X + self.spec.com_bias_x, 0.0])
        self.dt = config.SIM_TIMESTEP
        self.duration = self.traj.duration

        m = self.robot.model
        self.mocap_ids = {}
        for key, name in (("left_hand", "left_target"),
                          ("right_hand", "right_target")):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            self.mocap_ids[key] = int(m.body_mocapid[bid])

        arm = 0.0
        for name in ("left_shoulder_pitch_link", "right_shoulder_pitch_link"):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                arm += float(m.body_subtreemass[bid])
        self.arm_mass_ratio = arm / max(float(m.body_subtreemass[0]), 1e-9)

    # ------------------------------------------------------------------ #
    def keyframe_stream(self, fps=50.0):
        """把关键帧场景采样成 50 Hz 指令数组（目标作者，控制器只逐帧读）。"""
        n = max(2, int(round(self.duration * fps)) + 1)
        times = np.linspace(0.0, self.duration, n)
        builder = ArrayBuilder()
        for t in times:
            hands = self.traj.hand(float(t))
            builder.add(
                t, hands["left_hand"], hands["right_hand"],
                base_z=self.traj.base_z(float(t)),
                torso_pitch=float(self.traj.torso_pitch(float(t))[0]))
        return builder.build()

    def startup(self, stream, approach_s=2.0, hold_s=0.6):
        """从当前机器人手位平滑过渡到指令首帧（只用首帧）。"""
        hands = {
            key: (self.robot.data.site_xpos[self.robot.site_ids[key]].copy(),
                  self.robot.site_quat(key))
            for key in ("left_hand", "right_hand")
        }
        return StartupApproach(
            stream,
            hands["left_hand"][0], hands["left_hand"][1],
            hands["right_hand"][0], hands["right_hand"][1],
            base_z=float(self.robot.data.qpos[2]),
            torso_pitch=0.0, approach_s=approach_s, hold_s=hold_s)

    def set_camera(self, cam):
        cam.lookat[:] = [0.22, 0.0, 0.95]
        cam.distance = 2.6
        cam.azimuth = 125
        cam.elevation = -12
