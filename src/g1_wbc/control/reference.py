"""因果参考生成：二阶临界阻尼手部跟踪 + 因果姿态/平衡参考。

所有量只依赖当前和过去：
- 位置/速度/加速度由二阶滤波递推得到，不使用样条解析导数；
- 姿态由四元数 SLERP 递推，角速度/角加速度由相邻两拍差分；
- 平衡前馈用**当前**手部参考加速度（不再预览 t+0.15 s）。

真机部署时这一层与仿真完全一致：输入是 `CommandFrame` + 估计的机器人状态，
输出是 WBC 需要的 6-DOF 参考。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .. import config
from ..command.streams import CommandFrame
from ..utils import quat_error, quat_mul, quat_slerp


def clip_norm(vec, limit):
    vec = np.asarray(vec, float)
    norm = float(np.linalg.norm(vec))
    return vec * (limit / norm) if norm > limit else vec


@dataclass
class HandState:
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    quat: np.ndarray
    omega: np.ndarray
    alpha: np.ndarray


@dataclass
class RobotState:
    """姿态/平衡参考需要的机器人状态（plant 提供）。

    仿真与真机都只能给 `observation.FixedFootEstimator` 的输出：IMU + 关节
    + 模型估计出的浮基状态。`foot_anchor` 是启动时的脚 site 位姿（估计值），
    WBC 的足端任务用它，不再读仿真标称值。
    """

    t: float
    qpos: np.ndarray
    qvel: np.ndarray
    base_pos: np.ndarray
    base_quat: np.ndarray
    com: np.ndarray
    head_pos: np.ndarray
    torso_quat: np.ndarray
    head_quat: np.ndarray | None = None
    foot_contact: np.ndarray | None = None
    foot_anchor: dict | None = None
    tau_est: np.ndarray | None = None
    stamp: float | None = None
    source: str = "sim"


@dataclass
class PostureState:
    head_ref: np.ndarray
    head_gate: float
    base_z_ref: float
    base_xy_ref: np.ndarray
    base_quat_ref: np.ndarray
    torso_quat_ref: np.ndarray
    com_ref: np.ndarray
    torso_pitch: float


class HandReference(ABC):
    """手部目标 -> 6-DOF 参考。"""

    def reset(self, hands):
        """hands: {key: (pos, quat)} 初始实际手位。"""

    @abstractmethod
    def step(self, frame: CommandFrame, dt: float):
        ...


class CausalHandReference(HandReference):
    """二阶临界阻尼跟踪器（每个控制拍都更新）。

    指令 50 Hz、控制 500 Hz：同一帧会被保持 10 拍，滤波器在拍间连续
    推进，因此不会出现“阶跃 -> 速度突变”。目标位置不做速度封顶/时间
    缩放；只对滤波器内部加速度做数值上限（30 m/s²），防止异常帧把状态
    打飞。
    """

    def __init__(self, omega=40.0, max_speed=None, max_acc=30.0,
                 rot_tau=0.035, max_omega=12.0):
        self.omega = float(omega)
        self.max_speed = None if max_speed is None else float(max_speed)
        self.max_acc = float(max_acc)
        self.rot_tau = float(rot_tau)
        self.max_omega = float(max_omega)
        self.p = {}
        self.v = {}
        self.a = {}
        self.q = {}
        self.w = {}
        self.alpha = {}

    def reset(self, hands):
        for key in ("left_hand", "right_hand"):
            pos, quat = hands[key]
            self.p[key] = np.asarray(pos, float).copy()
            self.v[key] = np.zeros(3)
            self.a[key] = np.zeros(3)
            self.q[key] = np.asarray(quat, float).copy()
            self.w[key] = np.zeros(3)
            self.alpha[key] = np.zeros(3)

    def step(self, frame: CommandFrame, dt: float):
        out = {}
        for key in ("left_hand", "right_hand"):
            target, target_q = frame.hand(key)
            acc = (self.omega ** 2 * (target - self.p[key])
                   - 2.0 * self.omega * self.v[key])
            acc = clip_norm(acc, self.max_acc)
            v_old = self.v[key]
            v_new = v_old + acc * dt
            if self.max_speed is not None:
                v_new = clip_norm(v_new, self.max_speed)
            self.a[key] = (v_new - v_old) / dt
            self.p[key] = self.p[key] + v_new * dt
            self.v[key] = v_new

            alpha = 1.0 - np.exp(-dt / max(self.rot_tau, 1e-6))
            q_new = quat_slerp(self.q[key], target_q, alpha)
            w_old = self.w[key].copy()
            self.w[key] = clip_norm(
                quat_error(q_new, self.q[key]) / dt, self.max_omega)
            self.alpha[key] = (self.w[key] - w_old) / dt
            self.q[key] = q_new

            out[key] = HandState(
                pos=self.p[key].copy(), vel=self.v[key].copy(),
                acc=self.a[key].copy(), quat=self.q[key].copy(),
                omega=self.w[key].copy(), alpha=self.alpha[key].copy())
        return out


def _clamp_polygon(point, normals, offsets, margin):
    p = np.asarray(point, float).copy()
    for _ in range(8):
        violation = normals @ p - (offsets - margin)
        if violation.max() <= 0.0:
            break
        i = int(np.argmax(violation))
        p = p - violation[i] * normals[i]
    return p


class PostureReference(ABC):
    def reset(self, state: RobotState):
        ...

    @abstractmethod
    def step(self, frame: CommandFrame, hands, state: RobotState,
             dt: float) -> PostureState:
        ...


class HoldPosture(PostureReference):
    """站立姿态参考：头部水平锁初始位置、骨盆 XY 保持、高度/前倾因果滤波。

    - 骨盆高度与躯干前倾来自指令流（PICO 的 root 高度/躯干角），用一阶
      低通平滑；没有指令时保持初始值。
    - CoM 参考 = 初始支撑中心 + APA（当前手部参考加速度的低通），只使用
      已发生的手部加速度，不做未来预览。
    """

    def __init__(self, head_xy0, base_z0, base_xy0, base_quat0, torso_quat0,
                 com0, normals, offsets, arm_mass_ratio, gravity,
                 base_z_tau=0.12, pitch_tau=0.10,
                 apa_gain=config.BAL_APA_GAIN,
                 acc_tau=config.BAL_ACC_TAU,
                 com_margin=config.BAL_COM_MARGIN,
                 head_lean_gate_deg=config.WBC_HEAD_LEAN_GATE_DEG):
        self.head_xy0 = np.asarray(head_xy0, float).copy()
        self.base_z0 = float(base_z0)
        self.base_xy0 = np.asarray(base_xy0, float).copy()
        self.base_quat0 = np.asarray(base_quat0, float).copy()
        self.torso_quat0 = np.asarray(torso_quat0, float).copy()
        self.com0 = np.asarray(com0, float).copy()
        self.normals = np.asarray(normals, float)
        self.offsets = np.asarray(offsets, float)
        self.arm_mass_ratio = float(arm_mass_ratio)
        self.gravity = float(gravity)
        self.base_z_tau = float(base_z_tau)
        self.pitch_tau = float(pitch_tau)
        self.apa_gain = float(apa_gain)
        self.acc_tau = float(acc_tau)
        self.com_margin = float(com_margin)
        self.head_gate_deg = float(head_lean_gate_deg)
        self.base_z = self.base_z0
        self.pitch = 0.0
        self.apa = np.zeros(2)

    def reset(self, state: RobotState):
        self.base_z = self.base_z0
        self.pitch = 0.0
        self.apa = np.zeros(2)

    def step(self, frame: CommandFrame, hands, state: RobotState,
             dt: float) -> PostureState:
        a_bz = 1.0 - np.exp(-dt / max(self.base_z_tau, 1e-6))
        target_bz = self.base_z0 if frame.base_z is None else frame.base_z
        self.base_z += a_bz * (target_bz - self.base_z)

        a_p = 1.0 - np.exp(-dt / max(self.pitch_tau, 1e-6))
        target_pitch = 0.0 if frame.torso_pitch is None else frame.torso_pitch
        self.pitch += a_p * (target_pitch - self.pitch)

        q_pitch = np.array([np.cos(self.pitch / 2.0), 0.0,
                            np.sin(self.pitch / 2.0), 0.0])
        torso_quat = quat_mul(q_pitch, self.torso_quat0)

        # APA：当前手部参考加速度（左右平均）低通后映射到 CoM 参考
        acc = 0.5 * (hands["left_hand"].acc[:2] + hands["right_hand"].acc[:2])
        a_apa = 1.0 - np.exp(-dt / max(self.acc_tau, 1e-6))
        self.apa += a_apa * (acc - self.apa)
        arm_gain = (self.arm_mass_ratio * float(state.com[2])
                    / max(self.gravity, 1e-9))
        com_ref = _clamp_polygon(
            self.com0 + self.apa_gain * arm_gain * self.apa,
            self.normals, self.offsets, self.com_margin)

        if frame.torso_pitch is None:
            head_gate = 1.0
        else:
            head_gate = float(np.clip(
                1.0 - abs(self.pitch)
                / np.radians(max(self.head_gate_deg, 1e-6)), 0.0, 1.0))

        return PostureState(
            head_ref=self.head_xy0.copy(),
            head_gate=head_gate,
            base_z_ref=float(self.base_z),
            base_xy_ref=self.base_xy0.copy(),
            base_quat_ref=self.base_quat0.copy(),
            torso_quat_ref=torso_quat,
            com_ref=com_ref,
            torso_pitch=float(self.pitch),
        )
