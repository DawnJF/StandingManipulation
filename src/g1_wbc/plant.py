"""被控对象接口：控制器只依赖 `Plant`，不依赖 MuJoCo 或真机 SDK。

`Plant` 只暴露控制器需要的面：
- 状态：全部来自 `observation.FixedFootEstimator`（IMU + 关节 + 模型）；
- 执行：29 维关节力矩（action），然后推进一个控制周期。

`MujocoPlant` 先把仿真状态压成真机同样可得的 `SensorSample`（关节编码器 +
IMU），再走同一个估计器，所以控制器在仿真里也看不到骨盆真值/CoM/足底力。
仿真真值只出现在 `telemetry()["truth"]` 里，仅供评估，不进控制。

真机实现放在 `g1_wbc.deploy`，通过同一个 `Plant` 接口替换，核心链路不导入
任何 DDS/真机代码。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import mujoco
import numpy as np

from . import config
from .model import RobotModel
from .control.observation import FixedFootEstimator, SensorSample
from .control.reference import RobotState
from .control.servo import Servo
from .utils import mat_to_quat


class Plant(ABC):
    robot: RobotModel
    model = None
    data = None

    @property
    @abstractmethod
    def dt(self) -> float:
        ...

    @abstractmethod
    def reset(self):
        ...

    @abstractmethod
    def state(self) -> RobotState:
        """控制器可见状态（只能含真机可测/可算的量）。"""

    @abstractmethod
    def apply(self, tau):
        """下发动作（29 维关节力矩）。"""

    @abstractmethod
    def step(self):
        """推进一个控制周期；仿真步数由实现决定。"""

    @abstractmethod
    def hand_poses(self):
        """当前手部 site 位姿（仿真=估计值，与真机一致）。"""

    def foot_poses(self):
        return {}

    @abstractmethod
    def support_polygon(self):
        """支撑多边形：必须由估计状态正运动学给出，不能读仿真真值。"""

    def telemetry(self):
        """诊断量；`telemetry()["truth"]` 只允许评估使用，禁止进控制。"""
        return {}

    def sync(self, viewer):
        if viewer is not None:
            viewer.sync()

    def close(self):
        ...


class MujocoPlant(Plant):
    """MuJoCo 浮动基座 G1：力矩 -> 位置执行器反解 -> mj_step。

    `servo` 非空时模拟真机 LowCmd 纯位控：执行器增益改成下发的 kp/kd，
    命令经一拍延迟生效（对应“本拍算完、下一拍才执行”的 DDS 时序）。
    """

    def __init__(self, robot: RobotModel, n_substeps=1, servo: Servo | None = None):
        self.robot = robot
        self.model = robot.model
        self.data = robot.data
        self.n_substeps = max(1, int(n_substeps))
        self._dt = float(self.model.opt.timestep) * self.n_substeps
        self.act = np.asarray(robot.body_act_ids, int)
        self.qpos_adr = np.asarray(robot.body_qpos_adr, int)
        self.dof_adr = np.asarray(robot.body_dof_adr, int)
        self.servo = servo
        if servo is not None:
            # 位置执行器：force = kp*ctrl - kp*q - kd*dq，刚度同时出现在 gainprm 和 biasprm[1]。
            self.model.actuator_gainprm[self.act, 0] = servo.kp
            self.model.actuator_biasprm[self.act, 1] = -servo.kp
            self.model.actuator_biasprm[self.act, 2] = -servo.kd
        self.kp = self.model.actuator_gainprm[self.act, 0].copy()
        self.kv = -self.model.actuator_biasprm[self.act, 2].copy()
        self.q0 = self.data.qpos.copy()
        self._finger = robot.finger_ctrl
        self.estimator = FixedFootEstimator(robot, self._dt,
                                            home_base=robot.home_base)
        self._tau = np.zeros(robot.n_joints)
        self._state = None
        self._q = self.q0[self.qpos_adr].copy()
        self._dq = np.zeros(robot.n_joints)
        self._pending = None

    @property
    def dt(self) -> float:
        return self._dt

    def reset(self):
        d = self.data
        d.qpos[:] = self.q0
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, d)
        self._tau[:] = 0.0
        sample = self._sensor_sample()
        self._q, self._dq = sample.q.copy(), sample.dq.copy()
        self._pending = None
        self._state = self.estimator.reset(sample)

    # ------------------------------------------------------------------ #
    def _sensor_sample(self):
        """把仿真压成真机可得的同一份传感器数据（关节 + IMU）。"""
        d, r = self.data, self.robot
        if r.imu_site >= 0:
            sid = int(r.imu_site)
            R = d.site_xmat[sid].reshape(3, 3)
            quat = mat_to_quat(R)
            jr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, d, None, jr, sid)
            gyro = R.T @ (jr @ d.qvel)
        else:
            quat = d.qpos[3:7].copy()
            gyro = d.qvel[3:6].copy()
        return SensorSample(
            stamp=float(d.time),
            q=d.qpos[self.qpos_adr].copy(),
            dq=d.qvel[self.dof_adr].copy(),
            quat=quat,
            gyro=gyro,
            tau=None,
        )

    def _contact_flags(self):
        """仿真真值接触（只用于评估）。"""
        out = []
        for side in ("left", "right"):
            geoms = set(self.robot.foot_geoms.get(side, ()))
            hit = 0
            for i in range(self.data.ncon):
                con = self.data.contact[i]
                g1, g2 = int(con.geom1), int(con.geom2)
                if ((g1 in geoms and self.model.geom_bodyid[g2] == 0)
                        or (g2 in geoms and self.model.geom_bodyid[g1] == 0)):
                    hit += 1
            out.append(1.0 if hit > 0 else 0.0)
        return np.asarray(out, float)

    def state(self) -> RobotState:
        sample = self._sensor_sample()
        self._q, self._dq = sample.q.copy(), sample.dq.copy()
        self._state = self.estimator.update(sample, self._dt)
        return self._state

    def hand_poses(self):
        return self.estimator.hand_poses()

    def foot_poses(self):
        return self.estimator.foot_poses()

    def support_polygon(self):
        return self.estimator.support_polygon()

    def telemetry(self):
        d, r = self.data, self.robot
        foot_tilt = np.array([
            float(np.degrees(np.arccos(np.clip(
                d.site_xmat[r.site_ids[f"{s}_foot"]].reshape(3, 3)[2, 2],
                -1.0, 1.0))))
            for s in ("left", "right")])
        hands = {key: (d.site_xpos[r.site_ids[key]].copy(),
                       mat_to_quat(d.site_xmat[r.site_ids[key]].reshape(3, 3)))
                 for key in ("left_hand", "right_hand")}
        feet = {key: (d.site_xpos[r.site_ids[f"{key}_foot"]].copy(),
                      mat_to_quat(d.site_xmat[r.site_ids[f"{key}_foot"]]
                                  .reshape(3, 3)))
                for key in ("left", "right")}
        truth = {
            "qpos": d.qpos.copy(),
            "qvel": d.qvel.copy(),
            "base_pos": d.qpos[:3].copy(),
            "base_quat": d.qpos[3:7].copy(),
            "com": d.subtree_com[0].copy(),
            "head_pos": r.head_pos(),
            "head_quat": r.head_quat(),
            "hand_pos": np.concatenate([hands[k][0] for k in
                                        ("left_hand", "right_hand")]),
            "hand_quat": np.concatenate([hands[k][1] for k in
                                         ("left_hand", "right_hand")]),
            "foot_pos": np.concatenate([feet[k][0] for k in ("left", "right")]),
            "foot_contact": self._contact_flags(),
            "foot_tilt": foot_tilt,
            "margin": r.support_margin(d.subtree_com[0][:2],
                                       r.support_polygon()),
            "ncon": int(d.ncon),
        }
        est_contact = (self._state.foot_contact if self._state is not None
                       and self._state.foot_contact is not None
                       else np.ones(2))
        return {
            "ncon": int(d.ncon),
            "foot_contact": est_contact,
            "foot_tilt": foot_tilt,
            "ctrl": self.data.ctrl[self.act].copy(),
            "source": "sim",
            "truth": truth,
        }

    def apply(self, tau):
        d = self.data
        q = d.qpos[self.qpos_adr]
        qd = d.qvel[self.dof_adr]
        if tau is None:
            d.ctrl[self.act] = q
            d.ctrl[self.robot.finger_act_ids] = self._finger
            return
        self._tau = np.asarray(tau, float).copy()
        if self.servo is not None:
            # 真机位控：目标由本拍状态算出，下一拍才进执行器（固定一拍延迟）。
            target = self.servo.target(self._tau, self._q, self._dq)
            target = np.clip(target, self.robot.body_joint_lo,
                             self.robot.body_joint_hi)
            prev = target if self._pending is None else self._pending
            self._pending = target
            d.ctrl[self.act] = prev
        else:
            tau = self._tau - config.WBC_TAU_DAMP * qd
            ctrl = q + (tau + self.kv * qd) / np.maximum(self.kp, 1e-6)
            ctrl = np.clip(ctrl, self.robot.body_joint_lo,
                           self.robot.body_joint_hi)
            d.ctrl[self.act] = ctrl
        d.ctrl[self.robot.finger_act_ids] = self._finger

    def step(self):
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
