"""控制器接口与动力学 WBC 实现。"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .reference import PostureState, RobotState
from .wbc_dyn import WholeBodyWBC


class Controller(ABC):
    def reset(self, state: RobotState):
        ...

    @abstractmethod
    def step(self, t: float, hands, posture: PostureState,
             state: RobotState) -> np.ndarray | None:
        """返回 29 维关节力矩；None 表示本拍不更新（保持上一拍）。"""


class WbcController(Controller):
    """接触力 + 全身逆动力学 WBC，输出关节力矩。

    `control_every` 只用于降低求解频率（真机算力不足时），默认 1 = 500 Hz。
    求解失败时回退到重力/偏置补偿，绝不把力矩归零导致软腿。
    """

    def __init__(self, robot, plant, posture_q, control_every=1):
        self.robot = robot
        self.plant = plant
        self.wbc = WholeBodyWBC(robot, plant.data)
        self.posture = np.asarray(posture_q, float).copy()
        self.control_every = max(1, int(control_every))
        self._tick = 0
        self._held = None
        self.status = "uninitialized"
        self.solve_time = 0.0

    def reset(self, state: RobotState):
        self._tick = 0
        self._held = None
        self.status = "initialized"

    def step(self, t, hands, posture, state):
        if self._tick % self.control_every == 0:
            ref = {
                key: dict(pos=h.pos, vel=h.vel, acc=h.acc, quat=h.quat,
                          omega=h.omega, alpha=h.alpha)
                for key, h in hands.items()
            }
            tau = self.wbc.solve(
                ref, posture.com_ref, posture.base_z_ref, self.posture,
                torso_ref=posture.torso_quat_ref,
                head_ref=posture.head_ref, head_gate=posture.head_gate,
                base_quat_ref=posture.base_quat_ref,
                base_xy_ref=posture.base_xy_ref)
            self.solve_time = self.wbc.solve_time
            if tau is None:
                self.status = "failed"
                dof = self.robot.body_dof_adr
                tau = self.plant.data.qfrc_bias[dof].copy()
            else:
                self.status = "solved"
            self._held = tau
        self._tick += 1
        return self._held
