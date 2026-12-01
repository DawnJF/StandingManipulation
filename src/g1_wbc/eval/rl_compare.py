"""RL 日志（bodylog JSON）解析与同口径对比。

日志约定（已在 2026-11-26 的 bodylog 上逐项核对）：

- `xpos` / `xquat` 是世界系量，root 被固定在原点（`rootxpos` 全 0）；
- 29 个 body 的顺序：
  `0-5` 左腿、`6-11` 右腿、`12` pelvis、`13` waist_roll、
  `14` torso、`15-21` 左臂、`22-28` 右臂；
- 转到骨盆系：`p_body = R(rootquat)^T p_world`。

口径：
- 头 body pp：torso 位置 + torso 系下的头部偏移，再转骨盆系；
- 手 body 误差：RL 的 wrist 位置（含掌心 41.6 mm 偏移）转骨盆系，减去
  同一时刻的 PICO 源腕点（骨盆系）。严格口径不做任何偏置校准；另给出
  “每手常数偏置校准”版本，便于看清系统性 retarget 偏差。
- 平滑度：把 29 维 qvel 重采样到 31.75 Hz 后差分。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..command.pico import PicoJsonStream, hand_site_offsets
from ..utils import mat_to_quat, quat_error, quat_to_mat

# 日志中的 body 索引（已核对）
PELVIS = 12
WAIST_ROLL = 13
TORSO = 14
LEFT_WRIST = 21
RIGHT_WRIST = 28
LEFT_WRIST_ROLL = 20
RIGHT_WRIST_ROLL = 27

RL_HZ = 31.75


def load_log(path):
    raw = json.loads(Path(path).read_text())
    out = {
        "qpos": np.asarray(raw["qpos"], float),
        "qvel": np.asarray(raw["qvel"], float),
        "xpos": np.asarray(raw["xpos"], float).reshape(-1, 29, 3),
        "xquat": np.asarray(raw["xquat"], float).reshape(-1, 29, 4),
        "rootquat": np.asarray(raw["rootquat"], float),
    }
    if out["rootquat"].ndim == 1:
        out["rootquat"] = out["rootquat"].reshape(-1, 4)
    return out


def _rot_batch(q):
    q = np.asarray(q, float)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _resample(x, t_src, t_dst):
    flat = x.reshape(len(x), -1)
    out = np.empty((len(t_dst), flat.shape[1]))
    for k in range(flat.shape[1]):
        out[:, k] = np.interp(t_dst, t_src, flat[:, k])
    return out.reshape((len(t_dst),) + x.shape[1:])


def _head_body_offset(robot):
    """头部 mesh 在 torso 系下的固定偏移。"""
    d = robot.data
    tid = robot.body_ids["torso"]
    R = quat_to_mat(d.xquat[tid])
    return R.T @ (d.geom_xpos[robot.head_geom] - d.xpos[tid])


def rl_metrics(path, robot, stream: PicoJsonStream, duration=87.7,
               subwindow=30.75):
    log = load_log(path)
    N = len(log["qpos"])
    t = np.linspace(0.0, float(duration), N)
    Rq = np.transpose(_rot_batch(log["rootquat"]), (0, 2, 1))
    R_torso = _rot_batch(log["xquat"][:, TORSO])

    # ---- 头部 body pp ----
    head_off = _head_body_offset(robot)
    head_world = log["xpos"][:, TORSO] + np.einsum(
        "nij,j->ni", R_torso, head_off)
    head_body = np.einsum("nij,nj->ni", Rq, head_world)

    # ---- 头部 pitch（根系） ----
    R_head = np.einsum("nij,njk->nik", Rq, R_torso)
    pitch = np.degrees(-np.arctan2(R_head[:, 2, 0], R_head[:, 0, 0]))

    # ---- 手部：RL wrist site vs PICO 源腕点 ----
    offsets = hand_site_offsets(robot)
    hand_rl = {}
    hand_world = {}
    for side, idx in (("l", LEFT_WRIST), ("r", RIGHT_WRIST)):
        R = _rot_batch(log["xquat"][:, idx])
        world = log["xpos"][:, idx] + np.einsum(
            "nij,j->ni", R,
            offsets["left_hand" if side == "l" else "right_hand"])
        hand_world[side] = world
        hand_rl[side] = np.einsum("nij,nj->ni", Rq, world)

    tt, src_l, src_r = stream.source_hand_body()
    src = {"l": src_l, "r": src_r}
    tgt = {k: _resample(v, tt, t) for k, v in src.items()}
    err = {k: hand_rl[k] - tgt[k] for k in ("l", "r")}
    strict = np.sqrt(0.5 * (np.mean(np.sum(err["l"] ** 2, 1))
                            + np.mean(np.sum(err["r"] ** 2, 1)))) * 1e3
    cal = {k: err[k] - err[k].mean(0) for k in ("l", "r")}
    calibrated = np.sqrt(0.5 * (np.mean(np.sum(cal["l"] ** 2, 1))
                                + np.mean(np.sum(cal["r"] ** 2, 1)))) * 1e3

    # ---- 手部：RL wrist site vs 重定向掌心目标（本项目指标同口径） ----
    frames = stream.all_frames()
    t_cmd = np.array([f.t for f in frames])
    cmd = {
        "l": np.array([f.left_pos for f in frames]),
        "r": np.array([f.right_pos for f in frames]),
    }
    base0 = np.asarray(stream.retarget.base_pos, float)
    palm = {k: _resample(v - base0, t_cmd, t) for k, v in cmd.items()}
    perr = {k: hand_rl[k] - palm[k] for k in ("l", "r")}
    palm_rmse = np.sqrt(0.5 * (np.mean(np.sum(perr["l"] ** 2, 1))
                               + np.mean(np.sum(perr["r"] ** 2, 1)))) * 1e3

    # ---- 平滑度 ----
    t_rl = np.arange(t[0], t[-1] + 1e-9, 1.0 / RL_HZ)
    qv_r = _resample(log["qvel"], t, t_rl)
    acc = np.diff(qv_r, axis=0) * RL_HZ
    # 手部流畅度（与 WBC 指标同口径）：世界系掌心位置二阶差分
    palm = np.concatenate([hand_world["l"], hand_world["r"]], axis=1)
    palm_r = _resample(palm, t, t_rl)
    palm_acc = np.diff(palm_r, n=2, axis=0) * RL_HZ ** 2
    palm_acc_rms = float(np.sqrt(np.mean(np.sum(palm_acc ** 2, axis=1))))

    # ---- 手部姿态误差（RL wrist body vs 指令掌心姿态） ----
    rot = {"l": [], "r": []}
    for side, idx in (("l", LEFT_WRIST), ("r", RIGHT_WRIST)):
        R = _rot_batch(log["xquat"][:, idx])
        Rb = np.einsum("nij,njk->nik", Rq, R)
        for i in range(N):
            q_rl = mat_to_quat(Rb[i])
            q_t = frames[min(int(round(t[i] * stream.fps)),
                             len(frames) - 1)].hand(
                "left_hand" if side == "l" else "right_hand")[1]
            rot[side].append(np.degrees(np.linalg.norm(quat_error(q_t, q_rl))))
    rot_err = np.sqrt(0.5 * (np.mean(np.square(rot["l"]))
                             + np.mean(np.square(rot["r"]))))

    m30 = t <= subwindow

    def pp(a, m=None):
        a = a if m is None else a[m]
        return float(np.ptp(a) * 1e3)

    def sel(a, m):
        e = np.sqrt(0.5 * (np.sum(a["l"][m] ** 2, 1)
                           + np.sum(a["r"][m] ** 2, 1))) * 1e3
        return float(np.sqrt(np.mean(e ** 2)))

    return {
        "source": str(path),
        "frames": int(N),
        "duration_s": float(duration),
        "subwindow_s": float(subwindow),
        "head_body_pp_mm": {
            "full": {"x": pp(head_body[:, 0]), "y": pp(head_body[:, 1]),
                     "z": pp(head_body[:, 2])},
            "sub": {"x": pp(head_body[:, 0], m30),
                    "y": pp(head_body[:, 1], m30),
                    "z": pp(head_body[:, 2], m30)},
        },
        "head_pitch_pp_deg": {
            "full": float(np.ptp(pitch)),
            "sub": float(np.ptp(pitch[m30])),
        },
        "hand_body_rmse_mm": {
            "strict": float(strict),
            "calibrated": float(calibrated),
            "palm_target": float(palm_rmse),
            "strict_sub": sel(err, m30),
            "calibrated_sub": sel(cal, m30),
        },
        "hand_rot_err_deg": float(rot_err),
        "smoothness": {
            "joint_acc_rms_31_75hz": float(np.sqrt(np.mean(acc ** 2))),
            "joint_acc_rms_31_75hz_sub": float(np.sqrt(np.mean(
                acc[np.arange(len(acc)) < int(subwindow * RL_HZ)] ** 2))),
            "palm_acc_rms_31_75hz": palm_acc_rms,
        },
    }


def print_report(rl):
    h = rl["head_body_pp_mm"]
    p = rl["head_pitch_pp_deg"]
    e = rl["hand_body_rmse_mm"]
    s = rl["smoothness"]
    print("RL 基线（bodylog，duration={:.2f} s，{} 帧）".format(
        rl["duration_s"], rl["frames"]))
    print("  头 body pp 全窗 x/y/z: {:.1f} / {:.1f} / {:.1f} mm".format(
        h["full"]["x"], h["full"]["y"], h["full"]["z"]))
    print("  头 body pp 子窗 x/y/z: {:.1f} / {:.1f} / {:.1f} mm".format(
        h["sub"]["x"], h["sub"]["y"], h["sub"]["z"]))
    print("  pitch pp 全窗/子窗: {:.1f} / {:.1f} °".format(
        p["full"], p["sub"]))
    print("  手 body RMSE 严格/校准/掌心目标: {:.1f} / {:.1f} / {:.1f} mm"
          .format(e["strict"], e["calibrated"], e["palm_target"]))
    print("  手 body RMSE 子窗严格/校准: {:.1f} / {:.1f} mm".format(
        e["strict_sub"], e["calibrated_sub"]))
    print("  手姿态 RMSE: {:.2f} °".format(rl["hand_rot_err_deg"]))
    print("  关节 acc RMS @31.75Hz 全窗/子窗: {:.2f} / {:.2f} rad/s²".format(
        s["joint_acc_rms_31_75hz"], s["joint_acc_rms_31_75hz_sub"]))
    print("  手 acc RMS @31.75Hz: {:.2f} m/s²".format(
        s["palm_acc_rms_31_75hz"]))


if __name__ == "__main__":
    import argparse

    from .. import config
    from ..model import RobotModel

    ap = argparse.ArgumentParser(description="RL bodylog 指标")
    ap.add_argument("--rl", required=True)
    ap.add_argument("--pico", default=str(config.PKG_ROOT / "data" / "json"
                                           / "pico_stand.json"))
    ap.add_argument("--duration", type=float, default=87.7)
    args = ap.parse_args()
    robot = RobotModel(settle_time=0.5)
    from ..command.pico import PicoRetarget
    stream = PicoJsonStream(args.pico, PicoRetarget.from_robot(robot))
    print_report(rl_metrics(args.rl, robot, stream, duration=args.duration))
