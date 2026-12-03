"""Shared deployment parameters for the DDS controller and simulator."""
from dataclasses import dataclass, fields
import math
from pathlib import Path
import tomllib

from .config import REAL_CONTROL_HZ


@dataclass(frozen=True)
class DeploySettings:
    hz: float = REAL_CONTROL_HZ
    stand_seconds: float = 3.0
    stand_timeout: float = 5.0
    handoff_seconds: float = 1.0
    stop_seconds: float = 0.4
    state_timeout: float = 0.05
    command_timeout: float = 0.03
    sim_command_timeout: float = 0.05
    wbc_start_timeout: float = 2.0
    motor_temp_max: float = 75.0
    joint_margin: float = 0.02
    torque_rate: float = 8000.0
    torque_scale: float = 0.95
    # WBC 阶段各关节执行器阻尼（Nm·s/rad）：腿腰 2.0 抑制 250 Hz 下的深蹲振荡，
    # 手臂 0.5 抑制肩部越过限位的瞬时过冲；再大就会明显吃掉腕部力矩。
    wbc_kd: tuple = (2.0,) * 15 + (0.5,) * 14
    stop_kd: float = 2.0
    # 纯位置输出：把 WBC 力矩折成 LowCmd 位置目标（tau=0）。torque 保留原力矩模式。
    servo: str = "torque"
    servo_offset: float = 0.12  # 满力矩对应的位置偏差 [rad]
    # fixed：用 wbc_kd（腿/腰 2.0、手臂 0.5），与 WBC 假设的低层阻尼一致。
    # model：按模型执行器阻尼比随 kp 缩放（hip 约 35、knee 约 20），比 wbc_kd 大
    # 一个量级；fold 反解只能抵消“算目标那一刻”的 kd*dq，命令一滞后（250 Hz
    # 主循环 + 求解 4~5 ms）就变成执行器上的大误差力矩，实测会把机器人掀翻。
    servo_kd: str = "fixed"
    servo_kd_scale: float = 1.0
    start_joint_error: float = 0.35  # Zero disables the pre-takeover angle check.
    ready_joint_error: float = 0.12
    ready_joint_speed: float = 0.30
    start_max_tilt_deg: float = 15.0
    # Values follow BODY_JOINTS: L leg, R leg, waist, L arm, R arm.
    # 腿/腰增益按纯力矩保持整定：原值 (100/150/40) 下 CoM 会随踝关节下垂缓慢
    # 前移，约 2 s 越过脚尖。×4 后 8 s 仍稳定（CoM 裕度约 62 mm）。
    stand_kp: tuple = (400, 400, 400, 600, 160, 160) * 2 + (400, 320, 320) + (40,) * 14
    stand_kd: tuple = (8, 8, 8, 16, 8, 8) * 2 + (12, 12, 12) + (2,) * 14
    stand_q: tuple | None = None  # Default: settled RobotModel posture.
    manual_servo_gains: bool = False
    manual_servo_kp: tuple[float, ...] | None = None
    manual_servo_kd: tuple[float, ...] | None = None

    def __post_init__(self):
        optional_vectors = ("stand_q", "manual_servo_kp", "manual_servo_kd")
        vectors = ("stand_kp", "stand_kd", "wbc_kd") + optional_vectors
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name in vectors:
                if value is None and item.name in optional_vectors:
                    continue
                if (not isinstance(value, (list, tuple)) or len(value) != 29
                        or not all(type(x) in (int, float) and math.isfinite(x)
                                   for x in value)):
                    raise ValueError(f"{item.name} 必须提供 29 个有限数")
                if item.name == "manual_servo_kp" and min(value) <= 0:
                    raise ValueError("manual_servo_kp 的每项增益须大于 0")
                if item.name != "stand_q" and min(value) < 0:
                    raise ValueError(f"{item.name} 不允许负增益")
                object.__setattr__(self, item.name, tuple(value))
            elif item.name == "servo":
                if value not in ("torque", "fold", "lead"):
                    raise ValueError("servo 必须是 torque/fold/lead")
            elif item.name == "servo_kd":
                if value not in ("fixed", "model"):
                    raise ValueError("servo_kd 必须是 fixed/model")
            elif item.name == "manual_servo_gains":
                if type(value) is not bool:
                    raise ValueError("manual_servo_gains 必须是布尔值")
            elif item.name == "start_joint_error" and type(value) in (int, float) and value == 0:
                continue
            elif type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{item.name} 必须为有限正数")
        if self.torque_scale > 1 or self.hz > 500 or self.stand_timeout <= self.stand_seconds:
            raise ValueError("要求 torque_scale≤1、hz≤500 且 stand_timeout>stand_seconds")
        if self.start_max_tilt_deg >= 90:
            raise ValueError("真机接管前倾角阈值必须小于 90°")
        if self.manual_servo_gains:
            if self.servo == "torque":
                raise ValueError("--manual-servo-gains 需要 --servo lead 或 --servo fold")
            if self.manual_servo_kp is None or self.manual_servo_kd is None:
                raise ValueError("--manual-servo-gains 需要在配置中填写 manual_servo_kp 和 manual_servo_kd")


def read_settings(path=None, **overrides):
    data = {}
    if path is not None:
        with Path(path).open("rb") as stream:
            data = tomllib.load(stream)
        # Accept arrays saved before manual gains gained their own settings.
        for key in ("servo_kp", "servo_kd"):
            if isinstance(data.get(key), list):
                data.setdefault(f"manual_{key}", data.pop(key))
    data.update({key: value for key, value in overrides.items() if value is not None})
    return DeploySettings(**data)
