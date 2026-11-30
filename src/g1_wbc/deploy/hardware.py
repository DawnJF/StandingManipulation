"""G1 真机接口层：官方 `unitree_hg` DDS 报文 <-> 控制器内部量。

官方接口能拿到什么（unitree_sdk2 `unitree_hg` IDL）：

- `LowState_`：`tick`、`mode_pr`、`mode_machine`、`imu_state`、
  `motor_state[35]`、`wireless_remote[40]`；
- `IMUState_`：`quaternion(wxyz)`、`gyroscope`、`accelerometer`、`rpy`、
  `temperature`；
- `MotorState_`：`q`、`dq`、`ddq`、`tau_est`、`temperature[2]`、`vol`、
  `sensor[2]`、`motorstate`；
- `LowCmd_`：每个电机 `q`、`dq`、`tau`、`kp`、`kd`、`mode`。

**没有**：足底力/触觉、浮基世界位姿、浮基世界速度、CoM、绝对偏航基准。
这些只能由模型 + 关节 + IMU 估计，见 `estimator.py`。

本模块不依赖真机环境：`unitree_sdk2py` 只在 `connect()` 时导入。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

import numpy as np

from . import config

# 官方 G1 29-DOF 电机顺序（与 `config/g1_eman.yaml` 的 env_joint_names 一致）。
# 注意：名称是 MuJoCo 侧的名字，与官方 `*_joint` 名字一一对应但拼写不同
# （如 left_knee_pitch_joint <-> left_knee_joint）。
G1_JOINT_ORDER = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_pitch_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_pitch_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_pitch_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def model_to_hw_index(model_joint_names) -> np.ndarray:
    """模型关节顺序 -> 官方电机顺序的索引映射。

    当前 G1 模型顺序与官方一致，返回单位映射；一旦模型顺序变化，
    这里会直接报错而不是悄悄错位。
    """
    names = list(model_joint_names)
    if len(names) != len(G1_JOINT_ORDER):
        raise ValueError(f"关节数量不匹配：模型 {len(names)} vs 官方 29")
    missing = [n for n in G1_JOINT_ORDER if n not in names]
    if missing:
        raise ValueError(f"模型缺少官方关节：{missing}")
    return np.array([names.index(n) for n in G1_JOINT_ORDER], dtype=int)


@dataclass
class LowState:
    """一帧官方低层状态（已转成 numpy，关节按官方顺序）。"""

    stamp: float
    q: np.ndarray
    dq: np.ndarray
    tau_est: np.ndarray
    quat: np.ndarray  # wxyz，IMU/骨盆姿态
    gyro: np.ndarray  # 机体坐标系角速度
    acc: np.ndarray  # 机体坐标系线加速度
    temperature: np.ndarray
    mode_machine: int = 0
    tick: int = 0


@dataclass
class LowCmd:
    """一帧官方低层指令（关节按官方顺序）。"""

    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    kp: np.ndarray
    kd: np.ndarray

    @classmethod
    def zeros(cls, n=29):
        return cls(
            q=np.zeros(n),
            dq=np.zeros(n),
            tau=np.zeros(n),
            kp=np.zeros(n),
            kd=np.zeros(n),
        )


class RobotInterface(ABC):
    """真机/仿真统一的低层收发接口。"""

    @abstractmethod
    def connect(self): ...

    @abstractmethod
    def latest(self) -> LowState | None:
        """返回最新一帧（不阻塞）；没有新数据时返回上一帧。"""

    @abstractmethod
    def write(self, cmd: LowCmd): ...

    @abstractmethod
    def close(self): ...

    @property
    def connected(self) -> bool:
        return True


class UnitreeG1Interface(RobotInterface):
    """官方 DDS 接口：rt/lowstate 订阅，rt/lowcmd 发布。

    依赖 `unitree_sdk2py`，只在 `connect()` 时导入，因此本仓库的仿真、
    测试和文档生成都不需要安装官方 SDK。
    """

    def __init__(
        self,
        net_interface: str = "",
        domain_id: int = 0,
        lowstate_topic: str = "rt/lowstate",
        lowcmd_topic: str = "rt/lowcmd",
    ):
        self.net_interface = net_interface
        self.domain_id = int(domain_id)
        self.lowstate_topic = lowstate_topic
        self.lowcmd_topic = lowcmd_topic
        self._sub = None
        self._pub = None
        self._crc = None
        self._cmd = None
        self._latest = None
        self._stamp = 0.0

    def connect(self):
        if self._pub is not None:
            return
        import time as _time

        try:
            from unitree_sdk2py.core.channel import (
                ChannelFactoryInitialize,
                ChannelPublisher,
                ChannelSubscriber,
            )
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
            from unitree_sdk2py.utils.crc import CRC
        except ImportError as exc:
            raise RuntimeError(
                "真机模式需要官方 unitree_sdk2py；请在有 SDK 的机器上运行，"
                "或先确认 `python -c 'import unitree_sdk2py'` 可用。"
            ) from exc

        ChannelFactoryInitialize(self.domain_id, self.net_interface)
        self._crc = CRC()
        self._cmd = unitree_hg_msg_dds__LowCmd_()
        for i in range(29):
            self._cmd.motor_cmd[i].mode = 1
            self._cmd.motor_cmd[i].q = 0.0
            self._cmd.motor_cmd[i].dq = 0.0
            self._cmd.motor_cmd[i].tau = 0.0
            self._cmd.motor_cmd[i].kp = 0.0
            self._cmd.motor_cmd[i].kd = 0.0

        self._pub = ChannelPublisher(self.lowcmd_topic, LowCmd_)
        self._pub.Init()
        self._sub = ChannelSubscriber(self.lowstate_topic, LowState_)
        self._sub.Init(self._on_state, 10)
        self._time = _time

    def _on_state(self, msg):
        n = min(len(msg.motor_state), 29)  # 官方报文 35 槽，G1 只用前 29
        q = np.array([msg.motor_state[i].q for i in range(n)], float)
        dq = np.array([msg.motor_state[i].dq for i in range(n)], float)
        tau = np.array([msg.motor_state[i].tau_est for i in range(n)], float)
        temp = np.array([msg.motor_state[i].temperature[0] for i in range(n)], float)
        self._latest = LowState(
            stamp=self._time.perf_counter(),
            q=q,
            dq=dq,
            tau_est=tau,
            quat=np.asarray(msg.imu_state.quaternion, float).copy(),
            gyro=np.asarray(msg.imu_state.gyroscope, float).copy(),
            acc=np.asarray(msg.imu_state.accelerometer, float).copy(),
            temperature=temp,
            mode_machine=int(msg.mode_machine),
            tick=int(msg.tick),
        )

    def latest(self):
        return self._latest

    def write(self, cmd: LowCmd):
        if self._cmd is None:
            raise RuntimeError("接口未连接，先调用 connect()")
        for i in range(29):
            m = self._cmd.motor_cmd[i]
            m.mode = 1
            m.q = float(cmd.q[i])
            m.dq = float(cmd.dq[i])
            m.tau = float(cmd.tau[i])
            m.kp = float(cmd.kp[i])
            m.kd = float(cmd.kd[i])
        self._cmd.crc = self._crc.Crc(self._cmd)
        self._pub.Write(self._cmd)

    def close(self):
        self._sub = None
        self._pub = None
        self._latest = None


class SafetyState(Enum):
    IDLE = "idle"
    ENGAGED = "engaged"
    FAULT = "fault"
    ESTOP = "estop"


@dataclass
class SafetyLimits:
    tau_scale: float = config.REAL_TAU_SCALE
    state_timeout_s: float = config.REAL_STATE_TIMEOUT_S
    temp_max_c: float = config.REAL_TEMP_MAX_C
    joint_margin_rad: float = config.REAL_JOINT_MARGIN_RAD
    tau_rate_nm_s: float = config.REAL_TAU_RATE_NM_S


class SafetySupervisor:
    """最小但完整的安全层：有效期检查 + 关节/温度/力矩限幅 + 状态机。

    真机上任何一条不满足都必须进 FAULT/ESTOP 并输出零力矩，而不是继续解
    WBC。这里不替调用者做“起立/接管”动作，只保证输出侧不越界。
    """

    def __init__(self, limits: SafetyLimits | None = None):
        self.limits = limits or SafetyLimits()
        self.state = SafetyState.IDLE
        self.reason = ""
        self._tau_prev = None

    def engage(self):
        if self.state in (SafetyState.FAULT, SafetyState.ESTOP):
            return False
        self.state = SafetyState.ENGAGED
        self.reason = ""
        self._tau_prev = None
        return True

    def release(self):
        self.state = SafetyState.IDLE
        self.reason = ""
        self._tau_prev = None

    def estop(self):
        self.state = SafetyState.ESTOP
        self.reason = "estop"

    def check(self, low: LowState | None, now: float) -> bool:
        if self.state == SafetyState.ESTOP:
            return False
        if low is None:
            self._fault("no_lowstate")
            return False
        if now - low.stamp > self.limits.state_timeout_s:
            self._fault("lowstate_timeout")
            return False
        if np.any(low.temperature > self.limits.temp_max_c):
            self._fault("motor_overheat")
            return False
        return True

    def filter(self, tau, low, tau_lo, tau_hi, q_lo, q_hi, dt):
        """力矩限幅 + 关节软限位 + 变化率限制。

        注意：`tau_lo/tau_hi` 是力矩上限，`q_lo/q_hi` 是关节位置限位，
        两者不能混用。
        """
        tau = np.clip(np.asarray(tau, float) * self.limits.tau_scale, tau_lo, tau_hi)
        margin = self.limits.joint_margin_rad
        out_lo = (low.q < q_lo + margin) & (tau < 0.0)
        out_hi = (low.q > q_hi - margin) & (tau > 0.0)
        tau = np.where(out_lo | out_hi, 0.0, tau)
        if self._tau_prev is not None and dt > 0.0:
            step = self.limits.tau_rate_nm_s * dt
            tau = np.clip(tau, self._tau_prev - step, self._tau_prev + step)
        self._tau_prev = tau.copy()
        return tau

    def _fault(self, reason):
        self.state = SafetyState.FAULT
        self.reason = reason
