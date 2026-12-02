"""控制器接口与动力学 WBC 实现。

控制器只依赖 `RobotState`（仿真和真机都来自 `FixedFootEstimator`）+ 模型，
不直接读 `plant.data`，也不读仿真真值。仿真与真机因此走完全相同的求解
路径，信息集一致。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .reference import PostureState, RobotState
from .wbc import WholeBodyWBC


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

    def __init__(self, robot, posture_q, control_every=1, *, knee_guard=False):
        self.robot = robot
        self.wbc = WholeBodyWBC(robot, knee_guard=knee_guard)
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
        # 以当前状态为标称高度：真机的世界系原点在脚 site，不是仿真地面
        self.wbc.base_z0 = float(state.base_pos[2])
        self.wbc.com_z0 = float(state.com[2])
        self.wbc.update_state(state.qpos, state.qvel, state.foot_contact,
                              state.foot_anchor)

    def step(self, t, hands, posture, state):
        if self._tick % self.control_every == 0:
            self.wbc.update_state(state.qpos, state.qvel, state.foot_contact,
                                  state.foot_anchor)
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
                tau = self.wbc.d.qfrc_bias[dof].copy()
            else:
                self.status = "solved"
            self._held = tau
        self._tick += 1
        return self._held
