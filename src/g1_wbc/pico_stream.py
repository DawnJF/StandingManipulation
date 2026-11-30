"""PICO 全身录制（15 骨骼 JSON）-> 因果指令流。

与旧 `pico_motion.py` 的关键区别：旧实现用整段录制的**中位数**做朝向、
骨盆高度和躯干前倾的参考帧（离线标定，严格来说看到了未来数据）。这里
只在第一帧做标定，之后逐帧输出；控制器拿到的是 50 Hz 的流式指令。

标定内容（全部来自第 0 帧）：
- 身体朝向 yaw：双脚连线方向；
- 骨盆高度参考 z_ref：第 0 帧 root 高度；
- 躯干前倾参考 pitch_ref：第 0 帧 root->肩中点角度。

腕点 -> G1 掌心 site 的 41.6 mm 偏移仍然保留（与旧重定向一致）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .commands import CommandFrame, CommandStream, _as_frame
from .utils import mat_to_quat, quat_to_mat

BONES = (
    "root", "thigh_l", "calf_l", "foot_l", "ball_l",
    "thigh_r", "calf_r", "foot_r", "ball_r",
    "ua_l", "la_l", "hand_l", "ua_r", "la_r", "hand_r",
)
BONE_INDEX = {name: i for i, name in enumerate(BONES)}


def load_series(path):
    """读取中转格式，返回 (times, pos[N,15,3], quat[N,15,4] wxyz)。"""
    raw = json.loads(Path(path).read_text())
    fps = float(raw.get("mocap framrate", 50.0))
    poses = np.asarray(raw["g1_29dof"]["poses"], float)
    if poses.ndim != 2 or poses.shape[1] != len(BONES) * 7:
        raise ValueError(f"{path}: poses 形状 {poses.shape} 与 15 骨骼不符")
    poses = poses.reshape(len(poses), len(BONES), 7)
    times = np.arange(len(poses), dtype=float) / fps
    quat = poses[:, :, 3:7]
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = np.divide(quat, norm,
                     out=np.tile([1.0, 0.0, 0.0, 0.0],
                                 quat.shape[:2] + (1,)),
                     where=norm > 1e-9)
    return times, poses[:, :, :3].copy(), quat


def _rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def hand_site_offsets(robot):
    """掌心 site 在腕偏航 link 系下的实际偏移（左右 y 相反）。"""
    out = {}
    for key in ("left_hand", "right_hand"):
        sid = robot.site_ids[key]
        bid = robot.model.site_bodyid[sid]
        off = robot.data.site_xpos[sid] - robot.data.xpos[bid]
        out[key] = quat_to_mat(robot.data.xquat[bid]).T @ off
    return out


@dataclass
class PicoRetarget:
    """机器人侧的固定锚点：初始骨盆位置与左右掌心偏移。"""

    base_pos: np.ndarray
    left_site_offset: np.ndarray
    right_site_offset: np.ndarray

    @classmethod
    def from_robot(cls, robot):
        off = hand_site_offsets(robot)
        return cls(
            base_pos=np.asarray(robot.data.qpos[:3], float).copy(),
            left_site_offset=off["left_hand"].copy(),
            right_site_offset=off["right_hand"].copy(),
        )


class PicoJsonStream(CommandStream):
    """把 15 骨骼录制逐帧重定向成 G1 双手指令（50 Hz，因果）。"""

    def __init__(self, path, retarget: PicoRetarget, fps=None):
        self.path = Path(path)
        self.retarget = retarget
        self.times, self.pos, self.quat = load_series(self.path)
        self.fps = float(fps if fps is not None
                         else 1.0 / (self.times[1] - self.times[0]))
        self._duration = float(self.times[-1])
        self._cursor = -1
        self._cache = {}

        # ---- 只用第 0 帧标定 ----
        p0 = self.pos[0]
        fl = p0[BONE_INDEX["foot_l"]]
        fr = p0[BONE_INDEX["foot_r"]]
        axis = fl[:2] - fr[:2]
        self.yaw = float(np.arctan2(-axis[0], axis[1]))
        self._rot_yaw = _rz(-self.yaw)
        self.z_ref = float(p0[BONE_INDEX["root"], 2])
        self.pitch_ref = float(self._pitch_deg(0))
        self._body_cache = None

    # ------------------------------------------------------------------ #
    def _to_body(self, v):
        """世界系水平向量 -> 身体系（x 前、y 左）。"""
        R = self._rot_yaw[:2, :2]
        return R @ np.asarray(v, float)[:2]

    def _shoulder(self, i):
        return 0.5 * (self.pos[i, BONE_INDEX["ua_l"]]
                      + self.pos[i, BONE_INDEX["ua_r"]])

    def _pitch_deg(self, i):
        root = self.pos[i, BONE_INDEX["root"]]
        torso = self._shoulder(i) - root
        xy = self._to_body(torso[:2])
        return float(np.degrees(np.arctan2(xy[0], torso[2])))

    # ------------------------------------------------------------------ #
    def _frame(self, i):
        cached = self._cache.get(i)
        if cached is not None:
            return cached
        root = self.pos[i, BONE_INDEX["root"]]
        base0 = self.retarget.base_pos
        base_dz = float(root[2] - self.z_ref)
        base_z = float(base0[2] + base_dz)
        pitch = float(np.radians(self._pitch_deg(i) - self.pitch_ref))

        out = {}
        for side, key, site_off in (
                ("l", "left_hand", self.retarget.left_site_offset),
                ("r", "right_hand", self.retarget.right_site_offset)):
            hand = self.pos[i, BONE_INDEX[f"hand_{side}"]]
            R_body = self._rot_yaw @ Rotation.from_quat(
                self.quat[i, BONE_INDEX[f"hand_{side}"]][[1, 2, 3, 0]]
            ).as_matrix()

            pos = np.empty(3)
            pos[:2] = base0[:2] + self._to_body(hand[:2] - root[:2])
            pos[2] = base0[2] + (hand[2] - self.z_ref)
            pos = pos + R_body @ site_off

            q = mat_to_quat(R_body)
            out[key] = (pos, q)

        frame = _as_frame(self.times[i], out["left_hand"][0],
                          out["left_hand"][1], out["right_hand"][0],
                          out["right_hand"][1], base_z, pitch, seq=i)
        self._cache[i] = frame
        return frame

    # ------------------------------------------------------------------ #
    @property
    def duration(self) -> float:
        return self._duration

    def update(self, t: float) -> CommandFrame:
        idx = int(np.floor(max(float(t), 0.0) * self.fps + 1e-9))
        idx = min(max(idx, 0), len(self.times) - 1)
        self._cursor = idx
        return self._frame(idx)

    def reset(self):
        self._cursor = -1

    def all_frames(self):
        """按 50 Hz 返回全部指令帧（离线指标/对比用）。"""
        return [self._frame(i) for i in range(len(self.times))]

    @property
    def finished(self) -> bool:
        return self._cursor >= len(self.times) - 1

    # ------------------------------------------------------------------ #
    def source_hand_body(self):
        """源腕点在骨盆系下的位置（RL 对比用，50 Hz）。

        返回 (times, left[N,3], right[N,3])；不做掌心偏移、不做机器人锚点
        平移，只做 yaw 对齐，便于和 RL 日志的 wrist body 直接比较。
        """
        if self._body_cache is not None:
            return self._body_cache
        n = len(self.times)
        root = self.pos[:, BONE_INDEX["root"]]
        out = []
        for side in ("l", "r"):
            hand = self.pos[:, BONE_INDEX[f"hand_{side}"]]
            rel = np.empty((n, 3))
            for i in range(n):
                rel[i, :2] = self._to_body(hand[i, :2] - root[i, :2])
            rel[:, 2] = hand[:, 2] - root[:, 2]
            out.append(rel)
        self._body_cache = (self.times.copy(), out[0], out[1])
        return self._body_cache

    def torso_pitch_deg(self):
        return np.array([self._pitch_deg(i) - self.pitch_ref
                         for i in range(len(self.times))])
