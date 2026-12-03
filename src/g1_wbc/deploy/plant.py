"""真机 G1 的 `Plant` 实现：官方 DDS + 固定双脚估计 + 安全层。

这是 `g1_wbc.deploy` 路径的一部分；核心仿真链路（`g1_wbc.plant`）不导入
本模块。真机侧与仿真侧只共享 `Plant` 接口、参考、控制器和主循环。
"""

from __future__ import annotations

from dataclasses import replace
import time

import numpy as np

from .. import config as core
from ..model import RobotModel
from ..control.observation import FixedFootEstimator
from ..control.reference import RobotState
from ..control.servo import Servo
from ..plant import Plant
from ..utils import quat_to_mat
from . import config as real
from .hardware import (
    LowCmd,
    RobotInterface,
    SafetyLimits,
    SafetyState,
    SafetySupervisor,
    model_to_hw_index,
)


class G1Plant(Plant):
    """真机 G1：官方低层接口 + 固定双脚状态估计 + 安全层。

    默认 250 Hz：Python 版 WBC 单步 p95 已超过 2 ms，250 Hz 才能留出余量。
    """

    def __init__(
        self,
        robot: RobotModel,
        interface: RobotInterface | None,
        control_hz=real.REAL_CONTROL_HZ,
        limits: SafetyLimits | None = None,
        kd=real.REAL_KD,
        servo: Servo | None = None,
    ):
        self.robot = robot
        self.interface = interface
        self._dt = 1.0 / float(control_hz)
        self.estimator = FixedFootEstimator(robot, self._dt, home_base=robot.home_base)
        self.safety = SafetySupervisor(limits)
        self.kd = float(kd)
        self.servo = servo
        self.hw_to_model = model_to_hw_index(robot.body_joint_names)
        self._model_to_hw = np.argsort(self.hw_to_model)
        self._state = None
        self._tau = np.zeros(robot.n_joints)
        self._next_t = None
        self._cmd = LowCmd.zeros(robot.n_joints)
        self._lo = robot.body_joint_lo.copy()
        self._hi = robot.body_joint_hi.copy()
        lim = (
            np.abs(robot.model.actuator_forcerange[robot.body_act_ids, 0])
            * core.WBC_TAU_LIMIT_SCALE
        )
        self._tau_lo = -lim
        self._tau_hi = lim.copy()
        self._low = None
        self._last_tick = None

    @property
    def dt(self) -> float:
        return self._dt

    # ------------------------------------------------------------------ #
    def reset(self):
        self.interface.connect()
        deadline = time.perf_counter() + 2.0
        low = self.interface.latest()
        while low is None and time.perf_counter() < deadline:
            time.sleep(0.005)
            low = self.interface.latest()
        if low is None:
            raise RuntimeError("2 s 内没有收到 rt/lowstate，检查网口/DDS 域")
        self.reset_observation(low)
        self._tau[:] = 0.0
        self._next_t = time.perf_counter()

    def _sample_in_model_order(self, low):
        order = self._model_to_hw
        return replace(
            low, q=low.q[order], dq=low.dq[order], tau_est=low.tau_est[order]
        )

    def reset_observation(self, low):
        self._low = low
        self._last_tick = low.tick
        self._state = self.estimator.reset(self._sample_in_model_order(low))
        return self._state

    def observe(self, low, dt=None):
        self._low = low
        if self._state is None:
            return self.reset_observation(low)
        if low.tick != self._last_tick:
            self._last_tick = low.tick
            self._state = self.estimator.update(
                self._sample_in_model_order(low),
                self._dt if dt is None else dt,
            )
        return self._state

    def enable(self):
        return self.safety.engage()

    def disable(self):
        self.safety.release()
        self._write_zero()

    def estop(self):
        self.safety.estop()
        self._write_zero()

    def _write_zero(self):
        self.interface.write(LowCmd.zeros(self.robot.n_joints))

    # ------------------------------------------------------------------ #
    def state(self) -> RobotState:
        low = self.interface.latest()
        if low is None:
            if self._state is None:
                raise RuntimeError("没有 lowstate")
            return self._state
        return self.observe(low)

    def hand_poses(self):
        return self.estimator.hand_poses()

    def foot_poses(self):
        return self.estimator.foot_poses()

    def support_polygon(self):
        return self.estimator.support_polygon()

    def telemetry(self):
        low = self._low
        tilt = []
        for _key, (_pos, quat) in self.foot_poses().items():
            R = quat_to_mat(quat)
            tilt.append(float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))))
        return {
            "ncon": 0,
            "foot_contact": (
                np.zeros(2) if self._state is None else self._state.foot_contact
            ),
            "foot_tilt": np.asarray(tilt if tilt else [0.0, 0.0]),
            "ctrl": self._tau.copy(),
            "temperature": (None if low is None else low.temperature),
            "safety": self.safety.state.value,
            "safety_reason": self.safety.reason,
            "source": "g1",
        }

    def apply(self, tau):
        low = self._low if self._low is not None else self.interface.latest()
        self._low = low
        now = time.perf_counter()
        ok = self.safety.check(low, now)
        if tau is None:
            tau = np.zeros(self.robot.n_joints)
        if ok and self.safety.state != SafetyState.ENGAGED:
            ok = False
        if ok:
            tau_model = np.asarray(tau, float)
            tau_hw = tau_model[self.hw_to_model]
            self._tau = tau_model
            tau_hw = self.safety.filter(
                tau_hw,
                low,
                self._tau_lo[self.hw_to_model],
                self._tau_hi[self.hw_to_model],
                self._lo[self.hw_to_model],
                self._hi[self.hw_to_model],
                self._dt,
            )
            self._tau = tau_hw[self._model_to_hw].copy()
        else:
            tau_hw = np.zeros(self.robot.n_joints)
            self._tau = np.zeros(self.robot.n_joints)
        n = self.robot.n_joints
        if self.servo is not None and low is not None:
            # 纯位置输出：把限幅后的力矩折进位置目标，tau 置零。
            sample = self._sample_in_model_order(low)
            q_des = np.clip(
                self.servo.target(self._tau, sample.q, sample.dq), self._lo, self._hi
            )
            self._cmd = LowCmd(
                q=q_des[self.hw_to_model],
                dq=np.zeros(n),
                tau=np.zeros(n),
                kp=self.servo.kp[self.hw_to_model],
                kd=self.servo.kd[self.hw_to_model],
            )
        else:
            self._cmd = LowCmd(
                q=np.asarray(low.q, float) if low is not None else np.zeros(n),
                dq=np.zeros(n),
                tau=tau_hw,
                kp=np.zeros(n),
                kd=np.full(n, self.kd),
            )
        self.interface.write(self._cmd)

    def step(self):
        self._next_t += self._dt
        delay = self._next_t - time.perf_counter()
        if delay > 0.0:
            time.sleep(delay)
        else:
            # 超时：丢掉欠账，避免越追越慢
            self._next_t = time.perf_counter()

    def close(self):
        self.estop()
        self.interface.close()
