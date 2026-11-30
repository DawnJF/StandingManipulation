"""被控对象接口：仿真与真机共用同一份控制器。

`Plant` 只暴露控制器需要的最小面：
- 状态：qpos/qvel、骨盆位姿、CoM、头部点、躯干姿态；
- 执行：下发 29 维关节力矩，然后推进一个物理步。

真机实现只需替换 `MujocoPlant`：`apply()` 把力矩发给关节驱动器，
`step()` 等待下一个控制周期，`state()` 从机器人反馈读取同样的量。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import mujoco
import numpy as np

from . import config
from .model import RobotModel
from .reference import RobotState


class Plant(ABC):
    robot: RobotModel

    @property
    @abstractmethod
    def dt(self) -> float:
        ...

    @abstractmethod
    def reset(self):
        ...

    @abstractmethod
    def state(self) -> RobotState:
        ...

    @abstractmethod
    def apply(self, tau):
        ...

    @abstractmethod
    def step(self):
        ...

    @abstractmethod
    def hand_poses(self):
        ...

    def sync(self, viewer):
        if viewer is not None:
            viewer.sync()


class MujocoPlant(Plant):
    """MuJoCo 浮动基座 G1：力矩 -> 位置执行器反解 -> mj_step。"""

    def __init__(self, robot: RobotModel):
        self.robot = robot
        self.model = robot.model
        self.data = robot.data
        self._dt = float(self.model.opt.timestep)
        self.act = np.asarray(robot.body_act_ids, int)
        self.qpos_adr = np.asarray(robot.body_qpos_adr, int)
        self.dof_adr = np.asarray(robot.body_dof_adr, int)
        self.kp = self.model.actuator_gainprm[self.act, 0].copy()
        self.kv = -self.model.actuator_biasprm[self.act, 2].copy()
        self.q0 = self.data.qpos.copy()
        self._finger = robot.finger_ctrl

    @property
    def dt(self) -> float:
        return self._dt

    def reset(self):
        d = self.data
        d.qpos[:] = self.q0
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, d)

    def state(self) -> RobotState:
        d, r = self.data, self.robot
        return RobotState(
            t=float(d.time),
            qpos=d.qpos.copy(),
            qvel=d.qvel.copy(),
            base_pos=d.qpos[:3].copy(),
            base_quat=d.qpos[3:7].copy(),
            com=d.subtree_com[0].copy(),
            head_pos=r.head_pos(),
            torso_quat=d.xquat[r.body_ids["torso"]].copy(),
        )

    def hand_poses(self):
        return {key: (self.data.site_xpos[self.robot.site_ids[key]].copy(),
                      self.robot.site_quat(key))
                for key in ("left_hand", "right_hand")}

    def apply(self, tau):
        d = self.data
        q = d.qpos[self.qpos_adr]
        qd = d.qvel[self.dof_adr]
        if tau is None:
            d.ctrl[self.act] = q
            d.ctrl[self.robot.finger_act_ids] = self._finger
            return
        tau = np.asarray(tau, float) - config.WBC_TAU_DAMP * qd
        ctrl = q + (tau + self.kv * qd) / np.maximum(self.kp, 1e-6)
        ctrl = np.clip(ctrl, self.robot.body_joint_lo, self.robot.body_joint_hi)
        d.ctrl[self.act] = ctrl
        d.ctrl[self.robot.finger_act_ids] = self._finger

    def step(self):
        mujoco.mj_step(self.model, self.data)
