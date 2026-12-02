"""因果实时主循环：命令流 -> 参考 -> 控制器 -> 被控对象。

时刻 t 的信息边界：
- `stream.update(t)` 只返回时间戳 <= t 的指令；
- `CausalHandReference` / `HoldPosture` 只递推当前与历史状态；
- `Controller` 只读参考、姿态参考和当前机器人状态。

因此对任意两条前缀相同、未来不同的命令流，在分叉前的日志必须逐位相同
（tests/test_causality.py 会强制验证这一点）。

同一份循环同时驱动 `MujocoPlant` 与真机 Plant（`g1_wbc.deploy`）：状态一律由
`observation.FixedFootEstimator` 给出（仿真也先把状态压成关节 + IMU）；日志里
估计值写正常键，仿真真值写 `*_true` 键，只给指标使用。真机没有真值键。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import mujoco
import numpy as np

from .command.streams import CommandStream
from .control.controller import Controller
from .control.reference import HandReference, PostureReference
from .plant import Plant
from .utils import quat_to_mat

_VIEWER_SYNC_DT = 0.01


# 评估用真值（只有仿真提供；真机不写这些键，指标自动回退到估计值）
_TRUE_KEYS = ("qpos", "qvel", "base_pos", "base_quat", "com", "head_pos",
              "head_quat", "hand_pos", "hand_quat", "foot_pos",
              "foot_contact", "foot_tilt", "margin", "ncon")


def _empty_log():
    log = {k: [] for k in (
        "t", "cmd_t", "cmd_pos", "cmd_quat", "ref_pos", "ref_quat",
        "hand_pos", "hand_quat", "foot_pos", "foot_quat", "base_pos",
        "base_quat", "com", "com_ref", "head_pos", "head_quat", "qpos",
        "qvel", "ctrl", "tau", "margin", "ncon", "foot_contact",
        "foot_tilt", "status", "solve_time", "torso_pitch",
        "torso_pitch_cmd", "base_z_ref", "head_gate")}
    log.update({f"{k}_true": [] for k in _TRUE_KEYS})
    return log


def _torso_pitch_deg(quat):
    R = quat_to_mat(np.asarray(quat, float))
    return float(-np.degrees(np.arctan2(R[2, 0], R[0, 0])))


@dataclass
class RunnerResult:
    log: dict
    status: list
    steps: int
    wall_time: float
    startup_s: float


class RealtimeRunner:
    def __init__(self, stream: CommandStream, reference: HandReference,
                 posture: PostureReference, controller: Controller,
                 plant: Plant, log_every=1, sync_dt=_VIEWER_SYNC_DT,
                 drive_markers=False):
        self.stream = stream
        self.reference = reference
        self.posture = posture
        self.controller = controller
        self.plant = plant
        self.log_every = max(1, int(log_every))
        self.sync_dt = float(sync_dt)
        self.drive_markers = bool(drive_markers)
        self._marker_ids = {}
        if self.drive_markers and plant.model is not None:
            model = plant.model
            for key, name in (("left_hand", "left_target"),
                              ("right_hand", "right_target")):
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
                if bid >= 0:
                    self._marker_ids[key] = int(model.body_mocapid[bid])

    def run(self, duration=None, viewer=None, pace=False, speed=1.0,
            verbose=False, reset_plant=True):
        dt = self.plant.dt
        total = float(self.stream.duration if duration is None else duration)
        n = int(round(total / dt))
        startup_s = float(getattr(self.stream, "offset_s", 0.0))

        self.stream.reset()
        if reset_plant:
            self.plant.reset()
        self.reference.reset(self.plant.hand_poses())
        state = self.plant.state()
        self.posture.reset(state)
        self.controller.reset(state)

        robot = self.plant.robot
        sync_every = max(1, int(round(self.sync_dt / dt)))
        log = _empty_log()
        status = []
        steps = 0
        t_start = time.perf_counter()
        last_solve = 0.0
        zeros = np.zeros(robot.n_joints)
        zero_foot = np.zeros(6)
        zero_tilt = np.zeros(2)

        for step in range(n):
            if viewer is not None and not viewer.is_running():
                break
            t = step * dt
            frame, hands, state, posture, tau = control_step(
                t, dt, self.stream, self.reference, self.posture,
                self.controller, self.plant.state,
            )
            solve_time = float(getattr(self.controller, "solve_time", 0.0))
            if solve_time > 0.0:
                last_solve = solve_time
            self.plant.apply(tau)
            if self.drive_markers:
                for key, mid in self._marker_ids.items():
                    self.plant.data.mocap_pos[mid] = frame.hand(key)[0]
                    self.plant.data.mocap_quat[mid] = frame.hand(key)[1]

            if step % self.log_every == 0:
                mock = np.concatenate([frame.left_pos, frame.right_pos])
                moq = np.concatenate([frame.left_quat, frame.right_quat])
                rp = np.concatenate([hands["left_hand"].pos,
                                     hands["right_hand"].pos])
                rq = np.concatenate([hands["left_hand"].quat,
                                     hands["right_hand"].quat])
                hp = self.plant.hand_poses()
                foot = self.plant.foot_poses()
                tele = self.plant.telemetry()
                log["t"].append(t)
                log["cmd_t"].append(frame.t)
                log["cmd_pos"].append(mock)
                log["cmd_quat"].append(moq)
                log["ref_pos"].append(rp)
                log["ref_quat"].append(rq)
                log["hand_pos"].append(np.concatenate(
                    [hp["left_hand"][0], hp["right_hand"][0]]))
                log["hand_quat"].append(np.concatenate(
                    [hp["left_hand"][1], hp["right_hand"][1]]))
                log["foot_pos"].append(
                    np.concatenate([foot[k][0] for k in ("left", "right")])
                    if foot else zero_foot)
                log["foot_quat"].append(
                    np.concatenate([foot[k][1] for k in ("left", "right")])
                    if foot else np.zeros(8))
                log["base_pos"].append(state.base_pos.copy())
                log["base_quat"].append(state.base_quat.copy())
                log["com"].append(state.com.copy())
                log["com_ref"].append(np.asarray(posture.com_ref, float).copy())
                log["head_pos"].append(state.head_pos.copy())
                log["head_quat"].append(
                    state.head_quat if state.head_quat is not None
                    else robot.head_quat())
                log["qpos"].append(state.qpos.copy())
                log["qvel"].append(state.qvel.copy())
                log["ctrl"].append(tele.get("ctrl", zeros))
                log["tau"].append(zeros if tau is None
                                  else np.asarray(tau, float).copy())
                log["margin"].append(robot.support_margin(
                    state.com[:2], self.plant.support_polygon()))
                log["ncon"].append(int(tele.get("ncon", 0)))
                log["foot_contact"].append(
                    tele.get("foot_contact", state.foot_contact
                             if state.foot_contact is not None
                             else np.ones(2)))
                log["foot_tilt"].append(tele.get("foot_tilt", zero_tilt))
                log["status"].append(getattr(self.controller, "status",
                                             "unknown"))
                log["solve_time"].append(last_solve)
                log["torso_pitch"].append(_torso_pitch_deg(state.torso_quat))
                log["torso_pitch_cmd"].append(
                    float(np.degrees(posture.torso_pitch)))
                log["base_z_ref"].append(float(posture.base_z_ref))
                log["head_gate"].append(float(posture.head_gate))
                truth = tele.get("truth")
                if truth:
                    for key in _TRUE_KEYS:
                        if key in truth:
                            log[f"{key}_true"].append(
                                np.asarray(truth[key], float).copy())
                status.append(log["status"][-1])

            self.plant.step()
            steps += 1

            if verbose and step % 1000 == 0:
                err = max(np.linalg.norm(
                    log["hand_pos"][-1][3 * i:3 * i + 3]
                    - log["cmd_pos"][-1][3 * i:3 * i + 3]) for i in range(2))
                print(f"  [causal] t={t:6.2f}s cmd_t={frame.t:6.2f}s "
                      f"hand_err={err:.3f}m margin={log['margin'][-1]:+.3f} "
                      f"qp={last_solve * 1e3:.2f}ms "
                      f"status={status[-1]}", flush=True)

            if viewer is not None:
                if step % sync_every == 0:
                    viewer.sync()
                if pace:
                    delay = (t_start + (step + 1) * dt / max(speed, 1e-3)
                             - time.perf_counter())
                    if delay > 0.0:
                        time.sleep(delay)

            if self.stream.finished and t >= self.stream.duration:
                break

        if viewer is not None:
            viewer.sync()
        wall = time.perf_counter() - t_start
        for k in log:
            log[k] = np.asarray(log[k])
        return RunnerResult(log=log, status=status, steps=steps,
                            wall_time=wall, startup_s=startup_s)


def control_step(t, dt, stream, reference, posture_reference, controller, state_fn):
    """One causal tick shared by the deterministic and DDS runners."""
    frame = stream.update(t)
    hands = reference.step(frame, dt)
    state = state_fn()
    posture = posture_reference.step(frame, hands, state, dt)
    tau = controller.step(t, hands, posture, state)
    return frame, hands, state, posture, tau
