"""可观测量输入与浮基状态估计（仿真和真机共用同一份实现）。

控制器在 act 阶段只能拿到真机确实能给的东西（`unitree_hg` 低层报文）：

- 关节编码器：`q`、`dq`；
- IMU：姿态四元数、陀螺；
- 时间戳（以及可选的 `tau_est`）。

拿不到的量——骨盆世界位姿/速度、CoM、头部位置、足端接触力/滑移——必须
由本模块从上面这些量 + 模型算出来。`MujocoPlant` 也必须先把仿真状态压成
同一份 `SensorSample` 再调用这个估计器，因此控制器在仿真里同样拿不到真值。

固定双脚假设（本任务唯一可落地的方案）：

- 脚 site 在启动时钉住，用正运动学反解骨盆位置；
- 骨盆姿态 = IMU 姿态（相对启动帧）；IMU 装在躯干时用模型补偿腰关节；
- 线速度 = 位置差分 + 一阶低通；角速度 = 陀螺（IMU 在骨盆）或姿态差分；
- CoM / 头 / 手 / 脚 = 模型 + 关节角正运动学；
- 接触：脚 site 相对启动位置的残差（没有足底力，只能近似）。

不可补：真实足底力、摩擦系数、滑移量；单脚抬起/滑移时固定双脚假设失效，
姿态估计会漂移。
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .reference import RobotState
from ..utils import convex_hull_2d, mat_to_quat, quat_error, quat_to_mat


@dataclass
class SensorSample:
    """一帧真机可得的量（与 `deploy.hardware.LowState` 字段一致）。"""

    stamp: float
    q: np.ndarray
    dq: np.ndarray
    quat: np.ndarray        # wxyz，IMU 世界姿态
    gyro: np.ndarray        # IMU 系角速度 [rad/s]
    acc: np.ndarray | None = None
    tau: np.ndarray | None = None
    tick: int = 0


def _yaw_quat(quat):
    """取四元数的偏航分量（只保留绕 z 的旋转）。"""
    w, x, y, z = np.asarray(quat, float)
    yaw = np.arctan2(2.0 * (w * z + x * y),
                     1.0 - 2.0 * (y * y + z * z))
    return np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)])


class FixedFootEstimator:
    """IMU + 腿运动学 + 固定双脚假设的浮基状态估计。"""

    def __init__(self, robot, dt, home_base=None, correction_max=0.03,
                 vel_tau=0.02, contact_residual=0.04, omega_tau=0.02):
        self.robot = robot
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.dt = float(dt)
        self.correction_max = float(correction_max)
        self.vel_tau = float(vel_tau)
        self.contact_residual = float(contact_residual)
        self.omega_tau = float(omega_tau)
        # 世界系基准：标称站姿（模型常量）。真机流程要求在标称站姿启动，
        # 与仿真共用同一个常量，保证指令坐标系一致；不读取任何运行时真值。
        self.home_base = None if home_base is None else np.asarray(home_base, float)

        self.qpos_adr = np.asarray(robot.body_qpos_adr, int)
        self.dof_adr = np.asarray(robot.body_dof_adr, int)
        self.imu_site = int(getattr(robot, "imu_site", -1))
        self._imu_on_base = (self.imu_site < 0
                             or int(self.m.site_bodyid[self.imu_site]) == 1)

        self._base_pos = np.zeros(3)
        self._base_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self._v = np.zeros(3)
        self._omega = np.zeros(3)
        self._last_pos = np.zeros(3)
        self._prev_quat = self._base_quat.copy()
        self._R_frame = np.eye(3)
        self._R_imu_home = np.eye(3)
        self._foot0 = {}
        self._foot_anchor = {}
        self._residual = {"left": 0.0, "right": 0.0}
        self._ready = False

    # ------------------------------------------------------------------ #
    def reset(self, sample: SensorSample) -> RobotState:
        qj = np.asarray(sample.q, float)
        self._R_frame = (np.eye(3) if self.home_base is None
                         else quat_to_mat(_yaw_quat(self.home_base[3:7])))
        self._R_imu_home = self._R_frame.T @ quat_to_mat(sample.quat)

        if self.home_base is None:
            self._base_pos = np.zeros(3)
            base_quat = _yaw_quat(sample.quat)
        else:
            self._base_pos = self.home_base[:3].copy()
            base_quat = self.home_base[3:7].copy()

        for _ in range(3):
            self._fk(self._base_pos, base_quat, qj)
            base_quat = self._orientation_from_imu()

        if self.home_base is None:
            feet = self._feet()
            self._base_pos = -0.5 * (feet["left"][0] + feet["right"][0])
            self._fk(self._base_pos, base_quat, qj)

        self._base_quat = np.asarray(base_quat, float).copy()
        feet = self._feet()
        self._foot0 = {key: val[0].copy() for key, val in feet.items()}
        # WBC 的足端任务用 left_foot/right_foot 命名
        self._foot_anchor = {f"{key}_foot": (val[0].copy(), val[1].copy())
                             for key, val in feet.items()}
        self._v[:] = 0.0
        self._omega[:] = 0.0
        self._last_pos = self._base_pos.copy()
        self._prev_quat = self._base_quat.copy()
        self._residual = {"left": 0.0, "right": 0.0}
        self._ready = True
        mujoco.mj_comPos(self.m, self.d)
        return self._state(sample)

    def update(self, sample: SensorSample, dt: float) -> RobotState:
        if not self._ready:
            return self.reset(sample)
        dt = max(float(dt), 1e-6)
        qj = np.asarray(sample.q, float)
        self._R_imu_home = self._R_frame.T @ quat_to_mat(sample.quat)

        base_pos = self._base_pos.copy()
        base_quat = self._base_quat.copy()
        residual = {"left": 0.0, "right": 0.0}
        for _ in range(2):
            self._fk(base_pos, base_quat, qj)
            base_quat = self._orientation_from_imu()
            self._fk(base_pos, base_quat, qj)
            feet = self._feet()
            err = {key: self._foot0[key] - feet[key][0]
                   for key in ("left", "right")}
            residual = {key: float(np.linalg.norm(val))
                        for key, val in err.items()}
            corr = 0.5 * (err["left"] + err["right"])
            corr = np.clip(corr, -self.correction_max, self.correction_max)
            base_pos = base_pos + corr

        self._fk(base_pos, base_quat, qj)
        self._base_pos = base_pos
        self._base_quat = np.asarray(base_quat, float).copy()
        self._residual = residual

        v_raw = (base_pos - self._last_pos) / dt
        a = 1.0 - np.exp(-dt / max(self.vel_tau, 1e-6))
        self._v += a * (v_raw - self._v)
        self._last_pos = base_pos.copy()

        if self._imu_on_base:
            R_site = self.d.site_xmat[self.imu_site].reshape(3, 3) \
                if self.imu_site >= 0 else self._R_imu_home @ self._R_frame.T
            R_base = quat_to_mat(self._base_quat)
            omega_raw = (R_base.T @ R_site) @ np.asarray(sample.gyro, float)
        else:
            # IMU 不刚性连接骨盆时，陀螺含关节相对运动，改用姿态差分
            omega_raw = quat_error(self._base_quat, self._prev_quat) / dt
            omega_raw = quat_to_mat(self._base_quat).T @ omega_raw
        a_w = 1.0 - np.exp(-dt / max(self.omega_tau, 1e-6))
        self._omega += a_w * (omega_raw - self._omega)
        self._prev_quat = self._base_quat.copy()

        mujoco.mj_comPos(self.m, self.d)
        qvel = np.zeros(self.m.nv)
        qvel[:3] = self._v
        qvel[3:6] = self._omega
        qvel[self.dof_adr] = np.asarray(sample.dq, float)
        self.d.qvel[:] = qvel
        return self._state(sample)

    # ------------------------------------------------------------------ #
    def _fk(self, base_pos, base_quat, qj):
        self.d.qpos[:] = 0.0
        self.d.qpos[:3] = base_pos
        self.d.qpos[3:7] = base_quat
        self.d.qpos[self.qpos_adr] = qj
        mujoco.mj_kinematics(self.m, self.d)

    def _orientation_from_imu(self):
        if self.imu_site < 0:
            return mat_to_quat(self._R_imu_home)
        R_base = quat_to_mat(self.d.qpos[3:7])
        R_site = self.d.site_xmat[self.imu_site].reshape(3, 3)
        R_rel = R_base.T @ R_site          # 骨盆 -> IMU 的固定/关节相关旋转
        return mat_to_quat(self._R_imu_home @ R_rel.T)

    def _feet(self):
        out = {}
        for key in ("left", "right"):
            sid = self.robot.site_ids[f"{key}_foot"]
            out[key] = (self.d.site_xpos[sid].copy(),
                        mat_to_quat(self.d.site_xmat[sid].reshape(3, 3)))
        return out

    def _contact(self):
        """固定双脚假设下的粗略接触判据：脚 site 残差超过阈值判为离地。"""
        out = []
        for key in ("left", "right"):
            out.append(0.0 if self._residual[key] > self.contact_residual
                       else 1.0)
        return np.asarray(out, float)

    def _state(self, sample: SensorSample) -> RobotState:
        tau = getattr(sample, "tau", None)
        if tau is None:
            tau = getattr(sample, "tau_est", None)
        return RobotState(
            t=float(sample.stamp),
            qpos=self.d.qpos.copy(),
            qvel=self.d.qvel.copy(),
            base_pos=self._base_pos.copy(),
            base_quat=self._base_quat.copy(),
            com=self.d.subtree_com[0].copy(),
            head_pos=self.d.geom_xpos[self.robot.head_geom].copy(),
            torso_quat=self.d.xquat[self.robot.body_ids["torso"]].copy(),
            head_quat=mat_to_quat(
                self.d.geom_xmat[self.robot.head_geom].reshape(3, 3)),
            foot_contact=self._contact(),
            foot_anchor={key: (pos.copy(), quat.copy())
                         for key, (pos, quat) in self._foot_anchor.items()},
            tau_est=None if tau is None else np.asarray(tau, float).copy(),
            stamp=float(sample.stamp),
            source="fixed_foot",
        )

    # ------------------------------------------------------------------ #
    @property
    def residual(self):
        """固定双脚假设的脚 site 残差 [m]（可用于安全层降级）。"""
        return dict(self._residual)

    def hand_poses(self):
        out = {}
        for key in ("left_hand", "right_hand"):
            sid = self.robot.site_ids[key]
            out[key] = (self.d.site_xpos[sid].copy(),
                        mat_to_quat(self.d.site_xmat[sid].reshape(3, 3)))
        return out

    def foot_poses(self):
        return self._feet() if self._ready else {}

    def support_polygon(self):
        if not self._ready:
            return self.robot.support_polygon()
        pts = [self.d.geom_xpos[gid][:2]
               for gid in self.robot.foot_contact_geoms]
        return convex_hull_2d(pts)
