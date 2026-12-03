"""关节输出层：把 WBC 力矩折成位置伺服目标。

真机低层只有位置伺服稳定可靠（没有关节力矩传感器，摩擦/齿隙/延迟未建模），
所以把力矩折进位置目标。伺服的实际出力是

    tau_act = kp * (q_des - q) - kd * dq

要让它等于 WBC 下发的 tau，必须把 kd 这一项一起反解掉：

    q_des = q + (tau + kd * dq) / kp

少了 `kd*dq` 就等于白送一份 WBC 不知道的阻尼（腿的 kd 是 20~35，dq=2 rad/s
就有 40~70 Nm），QP 预测的运动和实际对不上，快动作和长时程会被拖垮。

`lead_s` 再补“本拍算目标、下一拍才生效”的滞后：把 dq*lead_s 加进目标，抵消
位置环在保持一拍内被 `kp*(q(t)-q_t)` 吃掉的那部分力矩。保持一拍 T 内误差力矩
从 0 线性长到 `-kp*T*dq`，平均值是 `-kp*T/2*dq`，所以 **lead 取 T/2**。取整拍
T 会过补偿成 `+kp*T/2*dq` 的负阻尼（250 Hz、knee 约 -2.2 Nm·s/rad），反而把
WBC 想要的阻尼抵消掉。

`kd` 必须是 **WBC 假设的那个阻尼**（`wbc_kd`：腿/腰 2.0、手臂 0.5），不能按
模型执行器阻尼比放大。fold 只能抵消“算目标那一刻”的 `kd*dq`；主循环 250 Hz、
求解 4~5 ms，目标在两次更新之间被保持，`kd*dq` 的变化量会直接变成误差力矩：
kd=35 时 dq 差 2 rad/s 就是 70 Nm，足以掀翻整机。模型比值（hip kd/kp≈0.05）
还会让 8 rad/s 的位置偏差异常大（0.4 rad，是满力矩偏差 0.12 的 3 倍）。

kp 按“满力矩对应 offset_rad 位置偏差”整定，位置偏差上限固定，低刚度关节
才不会丢力矩权限。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config

MODES = ("fold", "lead")


@dataclass(frozen=True)
class Servo:
    kp: np.ndarray
    kd: np.ndarray
    mode: str = "lead"
    lead_s: float = 0.0

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"servo mode 必须是 {MODES}，收到 {self.mode!r}")
        if np.any(np.asarray(self.kp) <= 0.0) or np.any(np.asarray(self.kd) < 0.0):
            raise ValueError("servo kp 必须为正、kd 不允许为负")

    def target(self, tau, q, dq):
        """由力矩与当前关节状态得到位置目标。"""
        dq = np.asarray(dq, float)
        offset = (np.asarray(tau, float) + self.kd * dq) / self.kp
        if self.mode == "lead":
            offset = offset + self.lead_s * dq
        return np.asarray(q, float) + offset


def for_robot(robot, mode="lead", lead_s=0.0, offset_rad=None, kd="fixed",
              kd_scale=1.0):
    """按模型力矩上限生成整机伺服参数（模型关节顺序）。

    `kd="fixed"` 用部署用的固定阻尼（腿/腰 2.0、手臂 0.5，与 `wbc_kd` 一致）；
    `kd="model"` 按模型执行器阻尼比同步缩放（kd/kp 保持模型原比例）。只有“关节
    真的按位置跟踪模型”时才该用 model；把 WBC 力矩折成位置目标时必须用 fixed，
    否则 kd 是 wbc_kd 的一个量级，目标一滞后就会变成大误差力矩。
    """
    offset = config.SERVO_OFFSET_RAD if offset_rad is None else float(offset_rad)
    if not np.isfinite(offset) or offset <= 0.0:
        raise ValueError("servo offset_rad 必须为正")
    m, act = robot.model, robot.body_act_ids
    tau_max = np.abs(m.actuator_forcerange[act, 0]) * config.WBC_TAU_LIMIT_SCALE
    kp = tau_max / offset
    if kd == "model":
        kp_model = m.actuator_gainprm[act, 0]
        kd_model = -m.actuator_biasprm[act, 2]
        damping = kd_model * kp / np.maximum(kp_model, 1e-6)
    elif kd == "fixed":
        damping = np.array(
            [config.SERVO_KD_LEG] * 15
            + [config.SERVO_KD_ARM] * (robot.n_joints - 15), float)
    else:
        raise ValueError("servo kd 必须是 fixed 或 model")
    return Servo(kp=kp, kd=damping * kd_scale, mode=mode, lead_s=float(lead_s))
