"""UE 命名骨骼录制（PICO BodyTracking）-> 15 骨骼中转 JSON。

源格式 data/json_ue/*.named-skeleton.json
----------------------------------------
frames[i].joints[j] = {name, position_cm, rotation_xyzw}
UE 世界系：x 前、y 右、z 上，厘米，四元数 xyzw，60 Hz 左右（时间戳有抖动）。

中转格式 data/json/*.json
-------------------------
{"gender","mocap framrate","g1_29dof":{"poses":[[x,y,z,qw,qx,qy,qz] * 15]}}
米、四元数 wxyz、50 Hz，x 前 / y 左 / z 上（机器人系，右手系）。

UE 是左手系（y 向右），因此 y 轴取反。对一个反射 M = diag(1,-1,1)，
姿态按 R' = M R M 变换；轴向量是伪向量，v' = det(M) M v = (-vx, vy, -vz)，
即 wxyz 四元数的 (w, x, y, z) -> (w, -x, y, -z)。

用法
----
    # 检查数据完整性 / Hold 段 / 双脚漂移
    python -m g1_wbc.tools.ue_mocap --input data/json_ue/<rec>.json --probe

    # 抽取双脚不动片段（秒，相对录制起点），写出中转 JSON 与源格式切片
    python -m g1_wbc.tools.ue_mocap --input data/json_ue/<rec>.json \
        --start 58.7 --end 146.4 --name pico_stand
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .. import config

SOURCE_DIR = config.PKG_ROOT / "data" / "json_ue"
TARGET_DIR = config.PKG_ROOT / "data" / "json"

BONES = (
    "RobotRoot",
    "thigh_l", "calf_l", "foot_l", "ball_l",
    "thigh_r", "calf_r", "foot_r", "ball_r",
    "upperarm_l_Rot", "lowerarm_l_Rot", "hand_l_Rot",
    "upperarm_r_Rot", "lowerarm_r_Rot", "hand_r_Rot",
)
MIRROR_Y = np.array([1.0, -1.0, 1.0])           # 位置：UE -> 机器人
MIRROR_Q = np.array([1.0, -1.0, 1.0, -1.0])     # wxyz：轴向量取反的 y 分量
OUT_FPS = 50


@dataclass
class Recording:
    path: Path
    meta: dict
    times: np.ndarray        # (N,)
    pos: np.ndarray          # (N, 15, 3) 米，UE 世界系
    quat: np.ndarray         # (N, 15, 4) wxyz，UE 世界系
    modes: np.ndarray        # (N,) str


def load_recording(path):
    """读取 named-skeleton JSON，返回按 BONES 重排的数组。"""
    path = Path(path)
    raw = json.loads(path.read_text())
    frames = raw["frames"]
    names = raw["skeleton"]["joint_names"]
    if sorted(names) != sorted(BONES):
        raise ValueError(f"{path}: 关节集合与预期的 15 骨骼不一致")
    order = [names.index(b) for b in BONES]

    t = np.empty(len(frames))
    pos = np.empty((len(frames), len(BONES), 3))
    quat = np.empty((len(frames), len(BONES), 4))
    for i, f in enumerate(frames):
        t[i] = f["time_seconds"]
        joints = f["joints"]
        p = np.array([joints[k]["position_cm"] for k in order], float) * 0.01
        q_xyzw = np.array([joints[k]["rotation_xyzw"] for k in order], float)
        pos[i] = p
        quat[i] = q_xyzw[:, [3, 0, 1, 2]]
    quat /= np.linalg.norm(quat, axis=2, keepdims=True)
    modes = np.array([f["mode"] for f in frames])
    return Recording(path, raw, t, pos, quat, modes)


# --------------------------------------------------------------------------- #
# 重采样
# --------------------------------------------------------------------------- #
def _slerp(q0, q1, w):
    """逐行球面插值；q0/q1 (N,4) wxyz，w (N,1)。短弧优先。"""
    dot = np.sum(q0 * q1, axis=1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), -1.0, 1.0)
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    small = sin_t < 1e-6
    a = np.where(small, 1.0 - w, np.sin((1.0 - w) * theta) / np.where(small, 1.0, sin_t))
    b = np.where(small, w, np.sin(w * theta) / np.where(small, 1.0, sin_t))
    q = a * q0 + b * q1
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def resample(rec, fps, t0, t1):
    """按固定帧率重采样 [t0, t1]，位置线性插值、姿态 slerp。"""
    n = int(round((t1 - t0) * fps)) + 1
    tq = t0 + np.arange(n) / fps
    idx = np.clip(np.searchsorted(rec.times, tq, side="right") - 1, 0, len(rec.times) - 2)
    frac = ((tq - rec.times[idx]) / (rec.times[idx + 1] - rec.times[idx]))[:, None]
    pos = rec.pos[idx] * (1.0 - frac[..., None]) + rec.pos[idx + 1] * frac[..., None]
    q0 = rec.quat[idx].reshape(-1, 4)
    q1 = rec.quat[idx + 1].reshape(-1, 4)
    w = np.repeat(frac, len(BONES), axis=0)
    quat = _slerp(q0, q1, w).reshape(n, len(BONES), 4)
    # 跨帧四元数符号连续，避免中转端插值时绕远路
    for i in range(1, n):
        flip = np.sum(quat[i] * quat[i - 1], axis=1) < 0.0
        quat[i, flip] *= -1.0
    return tq, pos, quat


# --------------------------------------------------------------------------- #
# 导出
# --------------------------------------------------------------------------- #
def canonical_poses(pos, quat):
    """UE 世界系 -> 机器人系（y 向左），返回中转格式的 poses 行。"""
    p = pos * MIRROR_Y
    q = quat * MIRROR_Q
    q /= np.linalg.norm(q, axis=2, keepdims=True)
    rows = np.concatenate([p, q], axis=2).reshape(len(p), -1)
    return rows


def write_intermediate(path, poses, fps=OUT_FPS):
    payload = {
        "gender": "male",
        "mocap framrate": int(fps),
        "g1_29dof": {"poses": [[round(float(v), 6) for v in row] for row in poses]},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")))
    return path


def _utc_iso(ms):
    return datetime.fromtimestamp(ms / 1e3, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def write_source_slice(path, rec, t0, t1):
    """把源格式的同一片段另存一份（时间归零、序号重排），便于追溯。"""
    frames = rec.meta["frames"]
    keep = [i for i, t in enumerate(rec.times) if t0 <= t <= t1]
    out_frames = []
    for seq, i in enumerate(keep):
        f = dict(frames[i])
        f["time_seconds"] = round(float(rec.times[i] - rec.times[keep[0]]), 6)
        f["sequence"] = seq
        out_frames.append(f)

    meta = dict(rec.meta)
    meta["frame_count"] = len(out_frames)
    counts = {}
    for f in out_frames:
        counts[f["mode"]] = counts.get(f["mode"], 0) + 1
    meta["mode_counts"] = counts
    meta["recording"] = dict(meta["recording"])
    meta["recording"]["frames_written"] = len(out_frames)
    meta["recording"]["started_utc"] = _utc_iso(out_frames[0]["capture_utc_ms"])
    meta["recording"]["ended_utc"] = _utc_iso(out_frames[-1]["capture_utc_ms"])
    meta["retention"] = dict(meta["retention"])
    meta["retention"]["total_written"] = len(out_frames)
    meta["source"] = {
        "file": rec.path.name,
        "session_id": rec.meta["recording"].get("session_id", ""),
        "time_range_s": [round(float(t0), 3), round(float(t1), 3)],
    }
    meta["frames"] = out_frames
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, separators=(",", ":")))
    return path


# --------------------------------------------------------------------------- #
# 检查
# --------------------------------------------------------------------------- #
def probe(rec):
    t = rec.times
    dt = np.diff(t)
    print(f"{rec.path.name}: {len(t)} 帧, {t[-1]:.2f} s, "
          f"dt 中位 {np.median(dt) * 1e3:.1f} ms (min {dt.min() * 1e3:.1f} / "
          f"max {dt.max() * 1e3:.1f}), 非单调 {int((dt <= 0).sum())} 帧, "
          f"非有限值 {int((~np.isfinite(rec.pos)).sum())} 个")
    qn = np.linalg.norm(rec.quat, axis=2)
    print(f"四元数模长 {qn.min():.5f}..{qn.max():.5f}")

    links = rec.meta["skeleton"]["links"]
    idx = {n: i for i, n in enumerate(BONES)}
    worst = 0.0
    for a, b in links:
        L = np.linalg.norm(rec.pos[:, idx[b]] - rec.pos[:, idx[a]], axis=1)
        worst = max(worst, float(L.std() * 1e3))
    print(f"骨骼长度最大标准差 {worst:.2f} mm（刚体应接近 0）")

    print("\n模式分段：")
    modes = rec.modes
    edges = np.flatnonzero(np.r_[True, modes[1:] != modes[:-1]])
    for k, i in enumerate(edges):
        end = edges[k + 1] if k + 1 < len(edges) else len(modes)
        print(f"  {modes[i]:<16s} {t[i]:7.2f}..{t[end - 1]:7.2f} s "
              f"({t[end - 1] - t[i]:6.2f} s, {end - i} 帧)")

    print("\n双脚水平漂移（1 s 窗口内相对窗首的最大位移 / 单脚离地高度）：")
    i_fl, i_fr = idx["foot_l"], idx["foot_r"]
    z0 = {q: float(np.median(rec.pos[:, q, 2])) for q in (i_fl, i_fr)}
    # 逐 5 s 打印一次，避免刷屏
    for tt in np.arange(0.0, t[-1] + 1e-9, 5.0):
        k = int(np.searchsorted(t, tt))
        if k >= len(t):
            break
        jj = int(np.searchsorted(t, t[k] - 1.0))
        d = max(np.max(np.linalg.norm(rec.pos[jj:k + 1, q, :2] - rec.pos[jj, q, :2], axis=1))
                for q in (i_fl, i_fr))
        lift = max(float(np.max(rec.pos[jj:k + 1, q, 2] - z0[q])) for q in (i_fl, i_fr))
        print(f"  t={tt:6.1f}  drift {d * 1e2:5.1f} cm  lift {lift * 1e2:5.1f} cm  "
              f"{rec.modes[k]}")


# --------------------------------------------------------------------------- #
def export(name, source, start, end, fps=OUT_FPS):
    rec = load_recording(source)
    if not (rec.times[0] <= start < end <= rec.times[-1]):
        raise ValueError(f"时间范围 {start}..{end} 超出录制 [{rec.times[0]:.2f}, "
                         f"{rec.times[-1]:.2f}]")
    _, pos, quat = resample(rec, fps, start, end)
    poses = canonical_poses(pos, quat)
    out_json = write_intermediate(TARGET_DIR / f"{name}.json", poses, fps)
    out_src = write_source_slice(SOURCE_DIR / f"{name}.named-skeleton.json",
                                 rec, start, end)
    dur = end - start
    print(f"[export] {name}: {dur:.2f} s, {len(poses)} 帧 @ {fps} Hz")
    print(f"  中转格式 -> {out_json}  ({out_json.stat().st_size / 1e6:.1f} MB)")
    print(f"  源格式切片 -> {out_src}  ({out_src.stat().st_size / 1e6:.1f} MB)")
    return out_json, out_src


def main():
    ap = argparse.ArgumentParser(description="UE named-skeleton 录制 -> 15 骨骼中转 JSON")
    ap.add_argument("--input", required=True, help="data/json_ue/*.named-skeleton.json")
    ap.add_argument("--probe", action="store_true", help="只打印完整性 / 分段 / 脚漂移")
    ap.add_argument("--start", type=float, help="片段起点 [s]")
    ap.add_argument("--end", type=float, help="片段终点 [s]")
    ap.add_argument("--name", help="输出文件名（不含扩展名）")
    ap.add_argument("--fps", type=float, default=OUT_FPS)
    args = ap.parse_args()

    rec = load_recording(args.input)
    if args.probe:
        probe(rec)
    if args.start is not None or args.end is not None:
        if args.start is None or args.end is None or not args.name:
            ap.error("导出需要同时给出 --start --end --name")
        export(args.name, args.input, args.start, args.end, args.fps)


if __name__ == "__main__":
    main()
