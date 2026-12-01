"""因果闭环指标：追踪、头部晃动、平衡、平滑度、指令延迟。

口径与 RL 日志对齐：
- 手/头 body 位置：目标用初始骨盆系，实际用当前骨盆系（`R_base^T`），
  与旧文档 3.6 节一致；
- 平滑度：在动作窗口内用 `np.interp` 重采样到 31.75 Hz 再差分；
- 摔倒：双脚离地 + 脚面倾斜、头部过低、骨盆倾倒、CoM 越界持续判据。
"""

from __future__ import annotations

import numpy as np

from .. import config
from ..utils import quat_error

RL_HZ = 31.75


def _quat_batch_to_mat(q):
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


def _arr(log, key):
    """优先取评估用真值（仿真提供），否则取控制器可见的估计值。"""
    alt = f"{key}_true"
    val = log.get(alt)
    if val is not None and len(val) == len(log["t"]):
        return np.asarray(val, float)
    return np.asarray(log[key], float)


def _body_positions(log, key, base_key="base_pos", base_quat_key="base_quat"):
    """把世界系位置（每帧 3 或 6 维）转到当前骨盆系。"""
    pos = _arr(log, key)
    base = _arr(log, base_key)
    R = _quat_batch_to_mat(_arr(log, base_quat_key))
    shape = pos.shape
    p = pos.reshape(len(pos), -1, 3)
    out = np.einsum("nij,nkj->nki", np.transpose(R, (0, 2, 1)),
                    p - base[:, None, :])
    return out.reshape(shape)


def _first_run(mask, need):
    if need <= 1:
        idx = np.flatnonzero(np.asarray(mask, bool))
        return int(idx[0]) if idx.size else -1
    run = 0
    for i, v in enumerate(mask):
        run = run + 1 if v else 0
        if run >= need:
            return i - need + 1
    return -1


def detect_fall(log):
    t = np.asarray(log["t"], float)
    if len(t) < 2:
        return {"fell": False, "fall_time_s": float(t[-1]) if len(t) else 0.0,
                "fall_reason": None, "fall_idx": -1}
    dt = float(t[1] - t[0])
    q = _arr(log, "qpos")
    x, y = q[:, 4], q[:, 5]
    tilt = np.degrees(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1, 1)))
    fc = _arr(log, "foot_contact")
    ft = _arr(log, "foot_tilt")
    margin = _arr(log, "margin")
    base_z = _arr(log, "base_pos")[:, 2]
    head_z = _arr(log, "head_pos")[:, 2]

    def n(dur):
        return max(1, int(round(dur / dt)))

    cand = []
    i = _first_run(tilt > config.FALL_TILT_DEG, n(config.FALL_TILT_S))
    if i >= 0:
        cand.append((i, "tipped"))
    foot_air = ((fc[:, 0] == 0) & (fc[:, 1] == 0)
                & (ft[:, 0] > 30.0) & (ft[:, 1] > 30.0))
    i = _first_run(foot_air, n(0.2))
    if i >= 0:
        cand.append((i, "foot_air_tilt"))
    i = _first_run(head_z < 0.45, n(0.2))
    if i >= 0:
        cand.append((i, "head_low"))
    i = _first_run(margin < config.FALL_COM_MARGIN_M, n(config.FALL_COM_S))
    if i >= 0:
        cand.append((i, "com_outside_support"))
    i = _first_run(base_z < config.FALL_BASE_Z_M, n(config.FALL_BASE_Z_S))
    if i >= 0:
        cand.append((i, "pelvis_on_ground"))

    if cand:
        i, reason = min(cand, key=lambda v: v[0])
        return {"fell": True, "fall_time_s": float(t[i]),
                "fall_reason": reason, "fall_idx": int(i)}
    return {"fell": False, "fall_time_s": float(t[-1]),
            "fall_reason": None, "fall_idx": len(t) - 1}


def _resample(x, t, hz):
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / hz)
    out = np.empty((len(grid),) + x.shape[1:])
    flat = x.reshape(len(x), -1)
    for k in range(flat.shape[1]):
        out[:, k] = np.interp(grid, t, flat[:, k])
    return out.reshape((len(grid),) + x.shape[1:])


def _estimator_metrics(log, mask):
    """估计误差：估计器输出 vs 仿真真值（只有仿真日志有 `*_true`）。"""
    t = log["t"]
    need = ("base_pos_true", "base_quat_true", "com_true",
            "hand_pos_true", "foot_contact_true")
    if not all(k in log and len(log[k]) == len(t) for k in need):
        return {}
    base_e = np.asarray(log["base_pos"], float)[mask]
    base_t = np.asarray(log["base_pos_true"], float)[mask]
    dpos = np.linalg.norm(base_e - base_t, axis=1)
    qe = np.asarray(log["base_quat"], float)[mask]
    qt = np.asarray(log["base_quat_true"], float)[mask]
    tilt = np.array([np.linalg.norm(quat_error(qt[i], qe[i]))
                      for i in range(len(qe))])
    com_e = np.asarray(log["com"], float)[mask]
    com_t = np.asarray(log["com_true"], float)[mask]
    hand_e = np.asarray(log["hand_pos"], float)[mask]
    hand_t = np.asarray(log["hand_pos_true"], float)[mask]
    fc_e = np.asarray(log["foot_contact"], float)[mask]
    fc_t = np.asarray(log["foot_contact_true"], float)[mask]
    return {
        "base_pos_rmse_mm": float(np.sqrt(np.mean(dpos ** 2)) * 1e3),
        "base_pos_max_mm": float(np.max(dpos) * 1e3),
        "base_tilt_rmse_deg": float(np.degrees(np.sqrt(np.mean(tilt ** 2)))),
        "com_rmse_mm": float(np.sqrt(np.mean(
            np.sum((com_e - com_t) ** 2, axis=1))) * 1e3),
        "hand_rmse_mm": float(np.sqrt(np.mean(
            np.sum((hand_e - hand_t) ** 2, axis=1))) * 1e3),
        "contact_mismatch_frac": float(np.mean(
            np.abs(fc_e - fc_t) > 0.5)) if fc_e.size else 0.0,
    }


def compute(res, robot, action_duration):
    log = res.log
    t = np.asarray(log["t"], float)
    if len(t) < 3:
        return {"steps": len(t), "duration_s": 0.0, "fell": None}
    dt = float(t[1] - t[0])
    startup = float(res.startup_s)
    fall = detect_fall(log)
    t_end = action_duration
    if fall["fell"]:
        t_end = min(t_end, fall["fall_time_s"])
    mask = (t >= startup) & (t <= startup + t_end)
    if not np.any(mask):
        mask = t >= startup

    cmd = np.asarray(log["cmd_pos"], float)
    hand = _arr(log, "hand_pos")
    ref = np.asarray(log["ref_pos"], float)
    base0 = _arr(log, "base_pos")[0]
    hand_body = _body_positions(log, "hand_pos")
    ref_body = _body_positions(log, "ref_pos")
    cmd_body = cmd - np.tile(base0, 2)[None, :]

    def combined(a):
        return np.sqrt(0.5 * (np.sum(a[:, :3] ** 2, 1)
                              + np.sum(a[:, 3:6] ** 2, 1)))

    e_cmd = combined(hand_body - cmd_body)
    e_ref = combined(hand_body - ref_body)
    e_world = combined(hand - cmd)

    cq = np.asarray(log["cmd_quat"], float)
    hq = _arr(log, "hand_quat")
    rot = np.stack([
        np.rad2deg([np.linalg.norm(quat_error(cq[i, 4 * k:4 * k + 4],
                                              hq[i, 4 * k:4 * k + 4]))
                    for i in range(len(t))])
        for k in range(2)], axis=1)

    head_body = _body_positions(log, "head_pos")
    head_pp = np.ptp(head_body[mask], axis=0) * 1e3

    q = _arr(log, "qpos")
    x, y = q[:, 4], q[:, 5]
    tilt = np.degrees(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1, 1)))
    qj = q[:, robot.body_qpos_adr]
    joint_margin = np.degrees(np.minimum(
        qj - robot.body_joint_lo, robot.body_joint_hi - qj))[:, :robot.n_nonarm]

    act = np.asarray(robot.body_act_ids, int)
    lim = np.abs(robot.model.actuator_forcerange[act, 0]) * config.WBC_TAU_LIMIT_SCALE
    lim = np.where(lim > 1e-6, lim, config.WBC_TAU_FALLBACK)
    tau = np.asarray(log["tau"], float)
    util = np.abs(tau) / np.maximum(lim, 1e-9)
    foot_tilt = _arr(log, "foot_tilt")
    hq_head = _arr(log, "head_quat")
    pitch = np.rad2deg(np.arcsin(np.clip(
        2.0 * (hq_head[:, 0] * hq_head[:, 2]
               - hq_head[:, 3] * hq_head[:, 1]), -1, 1)))

    foot = _arr(log, "foot_pos")
    foot_drift = np.linalg.norm(foot - foot[0], axis=1)
    qv = _arr(log, "qvel")[:, robot.body_dof_adr]
    qv_r = _resample(qv, t, RL_HZ)
    acc_r = np.diff(qv_r, axis=0) * RL_HZ
    palm = _arr(log, "hand_pos")
    palm_r = _resample(palm, t, RL_HZ)
    palm_acc_r = np.diff(palm_r, n=2, axis=0) * RL_HZ ** 2

    lag = t[mask] - startup - np.asarray(log["cmd_t"], float)[mask]
    status = np.asarray(log["status"], dtype=object)

    out = {
        "steps": int(len(t)),
        "duration_s": float(t[-1]),
        "action_window_s": [float(t[mask][0]), float(t[mask][-1])],
        "fell": fall["fell"],
        "fall_reason": fall["fall_reason"],
        "fall_time_s": fall["fall_time_s"] if fall["fell"] else None,
        "hand_pos_err_body_mm": {
            "rmse": float(np.sqrt(np.mean(e_cmd[mask] ** 2)) * 1e3),
            "mean": float(np.mean(e_cmd[mask]) * 1e3),
            "max": float(np.max(e_cmd[mask]) * 1e3),
        },
        "hand_pos_err_ref_mm": {
            "rmse": float(np.sqrt(np.mean(e_ref[mask] ** 2)) * 1e3),
            "mean": float(np.mean(e_ref[mask]) * 1e3),
            "max": float(np.max(e_ref[mask]) * 1e3),
        },
        "hand_pos_err_world_mm": {
            "rmse": float(np.sqrt(np.mean(e_world[mask] ** 2)) * 1e3),
        },
        "hand_rot_err_deg": {
            "rmse": float(np.sqrt(np.mean(rot[mask] ** 2))),
            "max": float(np.max(rot[mask])),
        },
        "head_body_pp_mm": {
            "x": float(head_pp[0]), "y": float(head_pp[1]),
            "z": float(head_pp[2]),
        },
        "head_pitch_pp_deg": float(pitch[mask].max() - pitch[mask].min()),
        "balance": {
            "margin_min_mm": float(np.min(_arr(log, "margin")[mask]) * 1e3),
            "foot_drift_max_mm": float(np.max(foot_drift[mask]) * 1e3),
            "tilt_max_deg": float(tilt[mask].max()),
            "foot_tilt_max_deg": float(foot_tilt[mask].max()),
            "base_z_min": float(_arr(log, "base_pos")[mask, 2].min()),
            "foot_contact_min": int(np.min(
                _arr(log, "foot_contact").astype(int)[mask])),
            "ncon_min": int(np.min(np.asarray(log["ncon"], int)[mask]))
            if len(log["ncon"]) else -1,
        },
        "torque": {
            "max_util": float(np.max(util[mask])),
            "max_util_nonarm": float(np.max(util[mask][:, :robot.n_nonarm])),
            "rms_util": float(np.sqrt(np.mean(util[mask] ** 2))),
            "joint_limit_min_margin_deg": float(np.min(joint_margin[mask])),
        },
        "smoothness": {
            "joint_acc_rms_31_75hz": float(np.sqrt(np.mean(acc_r ** 2))),
            "palm_acc_rms_31_75hz": float(np.sqrt(np.mean(
                np.sum(palm_acc_r ** 2, axis=1)))),
        },
        "controller": {
            "qp_failures": int(np.sum(status == "failed")),
            "qp_solved_steps": int(np.sum(status == "solved")),
            "solve_time_mean_ms": float(np.mean(log["solve_time"][mask]) * 1e3),
            "solve_time_p95_ms": float(np.percentile(
                log["solve_time"][mask], 95) * 1e3),
        },
        "latency": {
            "cmd_age_mean_ms": float(np.mean(lag) * 1e3),
            "cmd_age_p95_ms": float(np.percentile(lag, 95) * 1e3),
            "cmd_age_max_ms": float(np.max(lag) * 1e3),
        },
    }
    est = _estimator_metrics(log, mask)
    if est:
        out["estimator"] = est
    return out
