"""因果命令流：控制器在时刻 t 只能看到时间戳 <= t 的指令。

设计约束
--------
真机部署时指令来自网络（PICO 50 Hz、遥操作、上层规划器），控制器按固定
周期运行（500 Hz）。两者频率不同、网络还有抖动，因此不能假设“当前时刻
一定有一帧新指令”，也不能读取未来帧。

本模块把“指令”抽象成 `CommandFrame`，把“来源”抽象成 `CommandStream`：

    frame = stream.update(t)      # 只返回 stamp <= t 的最新一帧

`ArrayStream` 用于回放已录制的 50 Hz 指令数组（PICO JSON、关键帧场景），
`StartupApproach` 在起步阶段用首帧做平滑过渡（只用首帧，不看后续帧）。
控制器侧的平滑/微分由 `reference.CausalHandReference` 完成，全部是因果的
二阶滤波，不使用任何解析未来导数。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..utils import quat_slerp


@dataclass
class CommandFrame:
    """某一时刻的双手指令（世界系、掌心 site 位姿）以及可选的全身参考。"""

    t: float
    left_pos: np.ndarray
    left_quat: np.ndarray
    right_pos: np.ndarray
    right_quat: np.ndarray
    base_z: float | None = None
    torso_pitch: float | None = None
    seq: int = 0

    def hand(self, key):
        if key == "left_hand":
            return self.left_pos, self.left_quat
        if key == "right_hand":
            return self.right_pos, self.right_quat
        raise KeyError(key)


def _as_frame(t, left_pos, left_quat, right_pos, right_quat,
              base_z=None, torso_pitch=None, seq=0):
    return CommandFrame(
        t=float(t),
        left_pos=np.asarray(left_pos, float).copy(),
        left_quat=np.asarray(left_quat, float).copy(),
        right_pos=np.asarray(right_pos, float).copy(),
        right_quat=np.asarray(right_quat, float).copy(),
        base_z=None if base_z is None else float(base_z),
        torso_pitch=None if torso_pitch is None else float(torso_pitch),
        seq=int(seq),
    )


class CommandStream(ABC):
    """指令源接口。真机只需实现 `update` 与 `duration`。"""

    @property
    @abstractmethod
    def duration(self) -> float:
        """指令结束时间（秒）。实时无限流返回 inf。"""

    @abstractmethod
    def update(self, t: float) -> CommandFrame:
        """返回时间戳 <= t 的最新指令帧；t 必须单调不减。"""

    def reset(self):
        """回到起点，重新允许从 t=0 播放。"""

    @property
    def finished(self) -> bool:
        raise NotImplementedError


class ArrayStream(CommandStream):
    """已录制的 50 Hz 指令数组，按时间戳逐帧放出。

    录制文件的生成过程（例如从关键帧生成 50 Hz 目标）属于“指令作者”的
    工作；控制链只通过 `update(t)` 取当前帧，取不到未来帧。
    """

    def __init__(self, times, left_pos, left_quat, right_pos, right_quat,
                 base_z=None, torso_pitch=None):
        self.times = np.asarray(times, float)
        n = len(self.times)
        if n < 1:
            raise ValueError("指令流为空")
        self.left_pos = np.asarray(left_pos, float).reshape(n, 3)
        self.left_quat = np.asarray(left_quat, float).reshape(n, 4)
        self.right_pos = np.asarray(right_pos, float).reshape(n, 3)
        self.right_quat = np.asarray(right_quat, float).reshape(n, 4)
        self.base_z = (None if base_z is None
                       else np.asarray(base_z, float).reshape(n))
        self.torso_pitch = (None if torso_pitch is None
                            else np.asarray(torso_pitch, float).reshape(n))
        self._index = 0
        self._cursor = -1

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    @property
    def finished(self) -> bool:
        return self._cursor >= len(self.times) - 1

    def reset(self):
        self._cursor = -1

    def update(self, t: float) -> CommandFrame:
        # 只允许查询已到达的帧：searchsorted 保证 index 对应的 stamp <= t。
        idx = int(np.searchsorted(self.times, float(t), side="right") - 1)
        idx = min(max(idx, 0), len(self.times) - 1)
        self._cursor = idx
        return _as_frame(
            self.times[idx],
            self.left_pos[idx], self.left_quat[idx],
            self.right_pos[idx], self.right_quat[idx],
            None if self.base_z is None else self.base_z[idx],
            None if self.torso_pitch is None else self.torso_pitch[idx],
            seq=idx,
        )


class StartupApproach(CommandStream):
    """起步过渡：从机器人当前手位平滑走到首帧指令，然后开始播放。

    只使用首帧（t=0 已知），不使用任何后续帧。过渡结束后把源时钟整体
    后移 `approach_s + hold_s`，因此控制器看到的仍是同一个因果流。
    """

    def __init__(self, stream: CommandStream, left_pos, left_quat,
                 right_pos, right_quat, base_z, torso_pitch=0.0,
                 approach_s=2.0, hold_s=0.6):
        self.stream = stream
        self.p0 = {
            "left_hand": np.asarray(left_pos, float).copy(),
            "right_hand": np.asarray(right_pos, float).copy(),
        }
        self.q0 = {
            "left_hand": np.asarray(left_quat, float).copy(),
            "right_hand": np.asarray(right_quat, float).copy(),
        }
        self.base_z0 = float(base_z)
        self.torso_pitch0 = float(torso_pitch)
        self.approach_s = float(approach_s)
        self.hold_s = float(hold_s)
        self.offset_s = self.approach_s + self.hold_s
        self._first = None

    @property
    def duration(self) -> float:
        return self.offset_s + float(self.stream.duration)

    @property
    def finished(self) -> bool:
        return self.stream.finished

    def reset(self):
        self.stream.reset()
        self._first = None

    def _first_frame(self):
        if self._first is None:
            self._first = self.stream.update(0.0)
        return self._first

    def update(self, t: float) -> CommandFrame:
        first = self._first_frame()
        t = float(t)
        if t >= self.offset_s:
            # Use the source's exact endpoint so subtracting the offset cannot
            # round the final query below the last recorded frame.
            if t >= self.duration:
                return self.stream.update(self.stream.duration)
            return self.stream.update(t - self.offset_s)

        if t < self.approach_s and self.approach_s > 0.0:
            u = 0.5 - 0.5 * np.cos(np.pi * np.clip(t / self.approach_s, 0.0, 1.0))
        else:
            u = 1.0
        out = {}
        for key in ("left_hand", "right_hand"):
            p1, q1 = first.hand(key)
            out[key] = (self.p0[key] + u * (p1 - self.p0[key]),
                        quat_slerp(self.q0[key], q1, u))
        target_bz = self.base_z0 if first.base_z is None else first.base_z
        target_tp = (self.torso_pitch0 if first.torso_pitch is None
                     else first.torso_pitch)
        base_z = self.base_z0 + u * (target_bz - self.base_z0)
        pitch = self.torso_pitch0 + u * (target_tp - self.torso_pitch0)
        return _as_frame(t - self.offset_s, out["left_hand"][0],
                         out["left_hand"][1], out["right_hand"][0],
                         out["right_hand"][1], base_z, pitch, seq=-1)


class ArrayBuilder:
    """把逐帧计算的目标收集成 `ArrayStream`。"""

    def __init__(self):
        self.t = []
        self.left_pos = []
        self.left_quat = []
        self.right_pos = []
        self.right_quat = []
        self.base_z = []
        self.torso_pitch = []

    def add(self, t, left, right, base_z=None, torso_pitch=None):
        self.t.append(float(t))
        self.left_pos.append(np.asarray(left[0], float))
        self.left_quat.append(np.asarray(left[1], float))
        self.right_pos.append(np.asarray(right[0], float))
        self.right_quat.append(np.asarray(right[1], float))
        self.base_z.append(None if base_z is None else float(base_z))
        self.torso_pitch.append(None if torso_pitch is None
                                else float(torso_pitch))

    def build(self) -> ArrayStream:
        has_bz = all(v is not None for v in self.base_z)
        has_tp = all(v is not None for v in self.torso_pitch)
        return ArrayStream(
            self.t, self.left_pos, self.left_quat, self.right_pos,
            self.right_quat,
            base_z=self.base_z if has_bz else None,
            torso_pitch=self.torso_pitch if has_tp else None,
        )
