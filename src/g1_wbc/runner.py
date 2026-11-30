"""因果实时主循环：命令流 -> 参考 -> 控制器 -> 被控对象。

时刻 t 的信息边界：
- `stream.update(t)` 只返回时间戳 <= t 的指令；
- `CausalHandReference` / `HoldPosture` 只递推当前与历史状态；
- `Controller` 只读参考、姿态参考和当前机器人状态。

因此对任意两条前缀相同、未来不同的命令流，在分叉前的日志必须逐位相同
（tests/test_causality.py 会强制验证这一点）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import mujoco
import numpy as np

from .commands import CommandStream
from .controllers import Controller
from .plants import Plant
from .reference import HandReference, PostureReference

_VIEWER_SYNC_DT = 0.01


def _foot_contact_counts(model, data, robot):
    out = []
    for side in ("left", "right"):
        geoms = set(robot.foot_geoms.get(side, ()))
        count = 0
        for i in range(data.ncon):
            con = data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if ((g1 in geoms and model.geom_bodyid[g2] == 0)
                    or (g2 in geoms and model.geom_bodyid[g1] == 0)):
                count += 1
        out.append(count)
    return out


def _foot_tilt_deg(data, robot):
    out = []
    for side in ("left", "right"):
        R = data.site_xmat[robot.site_ids[f"{side}_foot"]].reshape(3, 3)
        out.append(float(np.degrees(np.arccos(
            np.clip(R[2, 2], -1.0, 1.0)))))
    return out


def _empty_log():
    return {k: [] for k in (
        "t", "cmd_t", "cmd_pos", "cmd_quat", "ref_pos", "ref_quat",
        "hand_pos", "hand_quat", "foot_pos", "foot_quat", "base_pos",
        "base_quat", "com", "com_ref", "head_pos", "head_quat", "qpos",
        "qvel", "ctrl", "tau", "margin", "ncon", "foot_contact",
        "foot_tilt", "status", "solve_time", "torso_pitch",
        "torso_pitch_cmd", "base_z_ref", "head_gate")}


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
        if self.drive_markers:
            model = plant.model
            for key, name in (("left_hand", "left_target"),
                              ("right_hand", "right_target")):
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
                if bid >= 0:
                    self._marker_ids[key] = int(model.body_mocapid[bid])

    def run(self, duration=None, viewer=None, pace=False, speed=1.0,
            verbose=False):
        dt = self.plant.dt
        total = float(self.stream.duration if duration is None else duration)
        n = int(round(total / dt))
        startup_s = float(getattr(self.stream, "offset_s", 0.0))

        self.stream.reset()
        self.plant.reset()
        self.reference.reset(self.plant.hand_poses())
        state = self.plant.state()
        self.posture.reset(state)
        self.controller.reset(state)

        robot = self.plant.robot
        model, data = self.plant.model, self.plant.data
        sync_every = max(1, int(round(self.sync_dt / dt)))
        log = _empty_log()
        status = []
        steps = 0
        t_start = time.perf_counter()
        last_solve = 0.0

        for step in range(n):
            if viewer is not None and not viewer.is_running():
                break
            t = step * dt
            frame = self.stream.update(t)
            hands = self.reference.step(frame, dt)
            state = self.plant.state()
            posture = self.posture.step(frame, hands, state, dt)
            tau = self.controller.step(t, hands, posture, state)
            solve_time = float(getattr(self.controller, "solve_time", 0.0))
            if solve_time > 0.0:
                last_solve = solve_time
            self.plant.apply(tau)
            if self.drive_markers:
                for key, mid in self._marker_ids.items():
                    data.mocap_pos[mid] = frame.hand(key)[0]
                    data.mocap_quat[mid] = frame.hand(key)[1]

            if step % self.log_every == 0:
                mock = np.concatenate([frame.left_pos, frame.right_pos])
                moq = np.concatenate([frame.left_quat, frame.right_quat])
                rp = np.concatenate([hands["left_hand"].pos,
                                     hands["right_hand"].pos])
                rq = np.concatenate([hands["left_hand"].quat,
                                     hands["right_hand"].quat])
                hp = {key: self.plant.hand_poses()[key][0]
                      for key in ("left_hand", "right_hand")}
                hq = {key: self.plant.hand_poses()[key][1]
                      for key in ("left_hand", "right_hand")}
                foot_pos = np.concatenate(
                    [data.site_xpos[robot.site_ids["left_foot"]],
                     data.site_xpos[robot.site_ids["right_foot"]]])
                foot_quat = np.concatenate(
                    [robot.site_quat("left_foot"),
                     robot.site_quat("right_foot")])
                log["t"].append(t)
                log["cmd_t"].append(frame.t)
                log["cmd_pos"].append(mock)
                log["cmd_quat"].append(moq)
                log["ref_pos"].append(rp)
                log["ref_quat"].append(rq)
                log["hand_pos"].append(np.concatenate([hp["left_hand"],
                                                       hp["right_hand"]]))
                log["hand_quat"].append(np.concatenate([hq["left_hand"],
                                                        hq["right_hand"]]))
                log["foot_pos"].append(foot_pos)
                log["foot_quat"].append(foot_quat)
                log["base_pos"].append(state.base_pos.copy())
                log["base_quat"].append(state.base_quat.copy())
                log["com"].append(state.com.copy())
                log["com_ref"].append(np.asarray(posture.com_ref, float).copy())
                log["head_pos"].append(state.head_pos.copy())
                log["head_quat"].append(robot.head_quat())
                log["qpos"].append(state.qpos.copy())
                log["qvel"].append(state.qvel.copy())
                log["ctrl"].append(data.ctrl.copy())
                log["tau"].append(np.zeros(robot.n_joints) if tau is None
                                  else np.asarray(tau, float).copy())
                log["margin"].append(
                    robot.support_margin(state.com[:2]))
                log["ncon"].append(data.ncon)
                log["foot_contact"].append(
                    _foot_contact_counts(model, data, robot))
                log["foot_tilt"].append(_foot_tilt_deg(data, robot))
                log["status"].append(getattr(self.controller, "status",
                                             "unknown"))
                log["solve_time"].append(last_solve)
                log["torso_pitch"].append(
                    float(-np.degrees(np.arctan2(
                        data.xmat[robot.body_ids["torso"]].reshape(3, 3)[2, 0],
                        data.xmat[robot.body_ids["torso"]].reshape(3, 3)[0, 0]))))
                log["torso_pitch_cmd"].append(
                    float(np.degrees(posture.torso_pitch)))
                log["base_z_ref"].append(float(posture.base_z_ref))
                log["head_gate"].append(float(posture.head_gate))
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
