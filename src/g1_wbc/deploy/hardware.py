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
import time

import numpy as np

from . import config
from .dds import G1_29_MODE, PR_MODE, LoopbackDDS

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
    按名称重排；缺少或重复的关节直接报错。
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
    mode_pr: int = 0
    wireless_remote: bytes = b""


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

    def __init__(self, net_interface="", domain_id=0,
                 lowstate_topic="rt/lowstate", lowcmd_topic="rt/lowcmd",
                 *, loopback=False):
        self.net_interface = net_interface
        self.domain_id = int(domain_id)
        self.lowstate_topic = lowstate_topic
        self.lowcmd_topic = lowcmd_topic
        self.loopback = loopback
        self._dds = None
        self._sub = self._pub = self._monitor = None
        self._latest = None
        self._mode_machine = None
        self.invalid_reason = None
        self._other_cmd_time = None
        self._other_publishers = 0
        self._command_readers = 0

    def connect(self):
        if self._sub is not None:
            return
        try:
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
            from unitree_sdk2py.utils.crc import CRC
        except ImportError as exc:
            raise RuntimeError("DDS 需要官方 SDK，请运行 scripts/setup_dds.sh") from exc

        self._cmd_type = LowCmd_
        self._crc = CRC()
        self._cmd = unitree_hg_msg_dds__LowCmd_()
        if self.loopback:
            self._dds = LoopbackDDS(self.domain_id)
            self._sub = self._dds.reader(self.lowstate_topic, LowState_)
        else:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber

            ChannelFactoryInitialize(self.domain_id, self.net_interface or None)
            self._sub = ChannelSubscriber(self.lowstate_topic, LowState_)
            self._sub.Init(self._on_state, 1)

    def watch_publishers(self):
        """Observe the command topic before creating our own publisher."""
        if self.loopback:
            from cyclonedds.core import Listener

            def on_match(_reader, status):
                self._other_publishers = status.current_count

            self._monitor = self._dds.reader(
                self.lowcmd_topic, self._cmd_type, Listener(on_subscription_matched=on_match),
            )
        else:
            from unitree_sdk2py.core.channel import ChannelSubscriber

            self._monitor = ChannelSubscriber(self.lowcmd_topic, self._cmd_type)
            self._monitor.Init(self._on_other_command, 1)

    def _on_other_command(self, _msg):
        self._other_cmd_time = time.perf_counter()

    def publisher_busy(self):
        if self.loopback:
            return self._other_publishers > 0
        return (self._other_cmd_time is not None
                and time.perf_counter() - self._other_cmd_time < 0.5)

    def _accepts_mode(self, mode_machine):
        if self._mode_machine is not None:
            return self._mode_machine == mode_machine
        return mode_machine == G1_29_MODE or (self.loopback and mode_machine == 0)

    @property
    def pd_only_sim(self):
        return self.loopback and self._mode_machine == 0

    def open_publisher(self, mode_machine):
        if self._pub is not None:
            raise RuntimeError("控制发布者已建立")
        if not self._accepts_mode(mode_machine):
            raise RuntimeError(f"不支持 mode_machine={mode_machine}，要求 G1 29-DOF")
        self._mode_machine = mode_machine
        self._close_monitor()
        if self.loopback:
            from cyclonedds.core import Listener

            def on_match(_writer, status):
                self._command_readers = status.current_count

            self._pub = self._dds.writer(
                self.lowcmd_topic, self._cmd_type, Listener(on_publication_matched=on_match),
            )
        else:
            from unitree_sdk2py.core.channel import ChannelPublisher

            self._pub = ChannelPublisher(self.lowcmd_topic, self._cmd_type)
            self._pub.Init()

    def publisher_matched(self):
        return self._pub is not None and (
            not self.loopback or self._command_readers > 0)

    def _on_state(self, msg):
        try:
            if len(msg.motor_state) != 35 or self._crc.Crc(msg) != msg.crc:
                raise ValueError("lowstate_crc_or_size")
            motors = msg.motor_state[:29]
            q = np.array([m.q for m in motors], float)
            dq = np.array([m.dq for m in motors], float)
            tau = np.array([m.tau_est for m in motors], float)
            temp = np.array([max(m.temperature) for m in motors], float)
            quat = np.array(msg.imu_state.quaternion, float)
            gyro = np.array(msg.imu_state.gyroscope, float)
            acc = np.array(msg.imu_state.accelerometer, float)
            if (not all(np.all(np.isfinite(v)) for v in (q, dq, tau, temp, quat, gyro, acc))
                    or not 0.9 <= np.linalg.norm(quat) <= 1.1):
                raise ValueError("lowstate_invalid_values")
            if not self._accepts_mode(msg.mode_machine) or msg.mode_pr != PR_MODE:
                raise ValueError(f"lowstate_mode: machine={msg.mode_machine}, pr={msg.mode_pr}")
            tick = int(msg.tick)
            if self._latest is not None:
                delta = (tick - self._latest.tick) & 0xffffffff
                if delta == 0 or delta >= 0x80000000:
                    return  # 重复或倒序不能刷新状态的接收时间。
            self._latest = LowState(
                stamp=time.perf_counter(), q=q, dq=dq, tau_est=tau,
                quat=quat / np.linalg.norm(quat), gyro=gyro, acc=acc,
                temperature=temp, mode_machine=int(msg.mode_machine), tick=tick,
                mode_pr=int(msg.mode_pr), wireless_remote=bytes(msg.wireless_remote),
            )
            if self._mode_machine is None:
                self.invalid_reason = None
        except Exception as exc:
            # 监听阶段允许下一条有效状态恢复，接管后锁存报文错误。
            self.invalid_reason = str(exc)

    def latest(self):
        if self.loopback and self._sub is not None:
            from cyclonedds.internal import InvalidSample

            for msg in self._sub.take(1):
                if not isinstance(msg, InvalidSample):
                    self._on_state(msg)
        return self._latest

    def _encode_pd_only(self, cmd: LowCmd):
        # switch_model reads tau but its MuJoCo loop applies only PD terms.
        # Fold feedforward into the setpoints, so it reaches the actuators once.
        q, dq, kp, kd = (np.array(value, dtype=float, copy=True)
                         for value in (cmd.q, cmd.dq, cmd.kp, cmd.kd))
        ff = np.asarray(cmd.tau)
        position = (ff != 0) & (kp >= 1.0)
        q[position] += ff[position] / kp[position]
        velocity = (ff != 0) & ~position
        pure_torque = velocity & (kd == 0)
        if np.any(pure_torque):
            # Match the requested torque at measured dq with a small damping gain.
            kd[pure_torque] = config.REAL_KD
            dq[pure_torque] = self._latest.dq[pure_torque]
        dq[velocity] += ff[velocity] / kd[velocity]
        return LowCmd(q, dq, np.zeros_like(ff), kp, kd)

    def write(self, cmd: LowCmd):
        if self._pub is None:
            raise RuntimeError("尚未接管，不能发送 LowCmd")
        fields = (cmd.q, cmd.dq, cmd.tau, cmd.kp, cmd.kd)
        if not all(np.shape(v) == (29,) and np.all(np.isfinite(v)) for v in fields):
            raise ValueError("LowCmd 必须包含 29 个有限值/字段")
        if self.pd_only_sim:
            cmd = self._encode_pd_only(cmd)
            fields = (cmd.q, cmd.dq, cmd.tau, cmd.kp, cmd.kd)
        self._cmd.mode_pr = PR_MODE
        self._cmd.mode_machine = self._mode_machine
        for i, motor in enumerate(self._cmd.motor_cmd):
            motor.mode = int(i < 29)
            if i < 29:
                motor.q, motor.dq, motor.tau, motor.kp, motor.kd = (
                    float(values[i]) for values in fields)
            else:
                motor.q = motor.dq = motor.tau = motor.kp = motor.kd = 0.0
        self._cmd.crc = self._crc.Crc(self._cmd)
        if self.loopback:
            if not self.publisher_matched():
                raise RuntimeError("仿真 LowCmd 订阅者已断开")
            self._pub.write(self._cmd)
        elif not self._pub.Write(self._cmd):
            raise RuntimeError("DDS LowCmd 发送失败")

    def _close_monitor(self):
        if self._monitor is not None and not self.loopback:
            self._monitor.Close()
        self._monitor = None

    def close(self):
        self._close_monitor()
        for name in ("_sub", "_pub"):
            endpoint = getattr(self, name)
            if endpoint is not None and not self.loopback:
                endpoint.Close()
            setattr(self, name, None)
        if self._dds is not None:
            self._dds.close()
            self._dds = None
        self._latest = None
        self._mode_machine = None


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
        self.limited_joints = 0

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
        requested = np.asarray(tau, float) * self.limits.tau_scale
        tau = np.clip(requested, tau_lo, tau_hi)
        margin = self.limits.joint_margin_rad
        if self._tau_prev is not None and dt > 0.0:
            step = self.limits.tau_rate_nm_s * dt
            tau = np.clip(tau, self._tau_prev - step, self._tau_prev + step)
        # 软限位优先于变化率，避免上一拍的力矩把关节继续推向限位。
        out_lo = (low.q <= q_lo + margin) & (tau < 0.0)
        out_hi = (low.q >= q_hi - margin) & (tau > 0.0)
        tau = np.where(out_lo | out_hi, 0.0, tau)
        self.limited_joints = int(np.count_nonzero(np.abs(tau - requested) > 1e-6))
        self._tau_prev = tau.copy()
        return tau

    def _fault(self, reason):
        self.state = SafetyState.FAULT
        self.reason = reason
