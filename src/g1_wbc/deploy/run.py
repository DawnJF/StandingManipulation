"""Operator-facing G1 controller for DDS simulation and Ethernet deployment."""
import argparse
from contextlib import contextmanager
from dataclasses import replace
from enum import Enum
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import select
import signal
import sys
import time

import numpy as np

from ..control.servo import Servo, for_robot
from ..model import RobotModel
from ..utils import quat_to_mat
from .dds import DdsProfile, wait_tick
from .hardware import LowCmd, SafetyLimits, SafetySupervisor, UnitreeG1Interface, model_to_hw_index
from .settings import read_settings
from .worker import Sources, Work, put_latest, solve_in_worker, take_latest


class Stage(Enum):
    LISTEN = "listen"
    PREPARE = "prepare_stand"
    READY = "ready"
    WAIT_WBC = "wait_wbc"
    HANDOFF = "handoff"
    ACTIVE = "wbc"
    STOP = "damping_stop"
    FAULT = "fault"


# Unitree wireless_remote[2:4] is a little-endian button bitmask.
REMOTE = (("stop", (1 << 5) | (1 << 9)), ("prepare", (1 << 5) | (1 << 12)),
          ("start", (1 << 4) | (1 << 8)), ("hold", (1 << 4) | (1 << 9)))
KEYS = {ord("s"): "prepare", ord(" "): "start", ord("h"): "hold", 27: "stop", ord("q"): "quit"}


@contextmanager
def keyboard():
    if not sys.stdin.isatty():
        yield lambda: set()
        return
    import termios
    import tty

    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    tty.setcbreak(fd)

    def read():
        if not select.select([fd], [], [], 0)[0]:
            return set()
        return {KEYS[b] for b in os.read(fd, 64) if b in KEYS}

    try:
        yield read
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original)


def release_motion_service():
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

    client = MotionSwitcherClient()
    client.SetTimeout(1.0)
    client.Init()
    code, mode = client.CheckMode()
    if code != 0 or not isinstance(mode, dict) or "name" not in mode:
        raise RuntimeError(f"MotionSwitcher 无法确认当前模式（{code}）")
    if mode["name"]:
        code, _ = client.ReleaseMode()
        if code != 0:
            raise RuntimeError(f"MotionSwitcher 释放失败（{code}）")
        code, mode = client.CheckMode()
        if code != 0 or not isinstance(mode, dict) or mode.get("name") != "":
            raise RuntimeError("MotionSwitcher 未确认释放完成")


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


class DdsSession:
    def __init__(self, profile, settings, robot, inbox, outbox, worker, source):
        self.profile, self.settings, self.source = profile, settings, source
        self.inbox, self.outbox, self.worker = inbox, outbox, worker
        self.iface = UnitreeG1Interface(profile.net, profile.domain, profile.lowstate,
                                       profile.lowcmd, loopback=profile.target == "sim")
        order = model_to_hw_index(robot.body_joint_names)
        self.order = order
        self.joint_names = [robot.body_joint_names[i] for i in order]
        self.lo, self.hi = robot.body_joint_lo[order], robot.body_joint_hi[order]
        low, high = robot.model.actuator_forcerange[robot.body_act_ids[order]].T
        self.tau_lo, self.tau_hi = low * settings.torque_scale, high * settings.torque_scale
        nominal_q = robot.home_qpos[robot.body_qpos_adr] if settings.stand_q is None else settings.stand_q
        self.stand = np.asarray(nominal_q)[order]
        if not np.all((self.stand > self.lo + settings.joint_margin)
                      & (self.stand < self.hi - settings.joint_margin)):
            raise ValueError("准备站姿超出关节软限位")
        self.kp = np.asarray(settings.stand_kp)[order]
        self.kd = np.asarray(settings.stand_kd)[order]
        self.wbc_kd = np.asarray(settings.wbc_kd)[order]
        self.servo = None
        if settings.servo != "torque":
            # 半拍 lead：位置目标保持一拍，误差力矩从 0 长到 -kp*T*dq，均值
            # -kp*T/2*dq；补偿 T/2 刚好抵消，整拍会过补偿成负阻尼。
            lead_s = 0.5 / settings.hz
            if settings.manual_servo_gains:
                self.servo = Servo(kp=np.asarray(settings.manual_servo_kp)[order],
                                   kd=np.asarray(settings.manual_servo_kd)[order],
                                   mode=settings.servo, lead_s=lead_s)
            else:
                gains = for_robot(robot, mode=settings.servo, lead_s=lead_s,
                                  offset_rad=settings.servo_offset, kd=settings.servo_kd,
                                  kd_scale=settings.servo_kd_scale)
                self.servo = replace(gains, kp=gains.kp[order], kd=gains.kd[order])
        self.stand_ff = robot.data.actuator_force[robot.body_act_ids[order]].copy()
        self.safety = SafetySupervisor(SafetyLimits(
            tau_scale=1.0, state_timeout_s=settings.state_timeout, temp_max_c=settings.motor_temp_max,
            joint_margin_rad=settings.joint_margin, tau_rate_nm_s=settings.torque_rate,
        ))
        self.stage = Stage.LISTEN
        self.since = time.perf_counter()
        self.reason = ""
        self.armed = False
        self.hold = False
        self.solution = None
        self.low = None
        self.remote = None
        self.start_q = None
        self.stable_since = None
        self.published = 0
        self.last_write = None
        self.last_command = None
        self.lowcmd_period_ms = None
        self.last_tick_at = None
        self.tick_period = 0.0
        self.last_stall_at = 0.0
        self.last_stall_ms = 0.0
        self.dt = 1.0 / settings.hz

    def transition(self, stage, reason=""):
        self.stage = stage
        self.since = time.perf_counter()
        self.reason = reason
        print(f"[DDS] {stage.value}" + (f" · {reason}" if reason else ""), flush=True)

    def events(self, low, keys):
        if low is not None and len(low.wireless_remote) >= 4:
            mask = int.from_bytes(low.wireless_remote[2:4], "little")
            if self.remote is not None:
                for action, combo in REMOTE:
                    if mask & combo == combo and (action == "stop" or self.remote & combo != combo):
                        keys.add(action)
            self.remote = mask
        return keys

    def check(self, low, now, starting=False):
        if self.iface.invalid_reason is not None:
            return self.iface.invalid_reason
        if not self.safety.check(low, now):
            return self.safety.reason
        if starting and self.profile.target == "g1":
            tilt = math.degrees(math.acos(np.clip(quat_to_mat(low.quat)[2, 2], -1.0, 1.0)))
            limit = self.settings.start_max_tilt_deg
            if tilt > limit:
                return f"接管前倾角 {tilt:.1f}° 超过 {limit:.1f}°"
        beyond = np.maximum(self.lo - low.q, low.q - self.hi)
        joint = int(np.argmax(beyond))
        if beyond[joint] > 0.05:
            return (f"joint_range · {self.joint_names[joint]} "
                    f"q={low.q[joint]:+.3f} rad, dq={low.dq[joint]:+.3f} rad/s, "
                    f"range=[{self.lo[joint]:+.3f}, {self.hi[joint]:+.3f}] rad, "
                    f"excess={beyond[joint]:.3f} rad")
        if starting and self.profile.target == "g1":
            errors = np.abs(low.q - self.stand)
            joint = int(np.argmax(errors))
            angle_limit = self.settings.start_joint_error
            if angle_limit > 0 and errors[joint] > angle_limit:
                return (f"关节角偏离准备站姿 · {self.joint_names[joint]} "
                        f"偏差 {errors[joint]:.3f} rad（阈值 {angle_limit:.3f}）")
            speeds = np.abs(low.dq)
            joint = int(np.argmax(speeds))
            speed_limit = self.settings.ready_joint_speed
            if speeds[joint] > speed_limit:
                return (f"关节速度过高 · {self.joint_names[joint]} "
                        f"{speeds[joint]:.3f} rad/s（阈值 {speed_limit:.3f}）")
        return None

    def prepare(self, low, now):
        reason = self.check(low, now, starting=True)
        if reason or now - self.since < 0.5 or self.iface.publisher_busy():
            print(f"[DDS] 暂不能准备 · {reason or '正在发现对端或已有控制发布者'}", flush=True)
            return
        self.iface.open_publisher(low.mode_machine)
        if self.iface.pd_only_sim:
            print("[DDS] 仿真 machine=0 · LowCmd 前馈转换为 PD 目标", flush=True)
        elif self.profile.target == "sim":
            print(f"[DDS] 仿真 machine={low.mode_machine} · LowCmd 直接发送 tau + PD", flush=True)
        if self.profile.target == "g1":
            # This RPC runs while unarmed. Once commands are enabled, the sender
            # never waits on a mode change or a WBC solve.
            release_motion_service()
        else:
            deadline = time.perf_counter() + 1.0
            while not self.iface.publisher_matched() and time.perf_counter() < deadline:
                time.sleep(0.01)
            if not self.iface.publisher_matched():
                raise RuntimeError("仿真 LowCmd 订阅者未连接")
        self.armed = True
        fresh = self.iface.latest()
        reason = self.check(fresh, time.perf_counter(), starting=True)
        if reason:
            raise RuntimeError(reason)
        if "stop" in self.events(fresh, set()):
            self.transition(Stage.STOP, "接管时收到停止")
            return
        self.start_q = fresh.q.copy()
        self.transition(Stage.PREPARE)

    def write(self, command):
        self.iface.write(command)
        self.last_command = command
        sent_at = time.perf_counter()
        if self.last_write is not None:
            self.lowcmd_period_ms = (sent_at - self.last_write) * 1000
        self.last_write = sent_at
        self.published += 1

    def damping(self):
        cmd = LowCmd.zeros()
        cmd.kd.fill(self.settings.stop_kd)
        return cmd

    def limit(self, cmd, low, now):
        pd = cmd.kp * (cmd.q - low.q) + cmd.kd * (cmd.dq - low.dq)
        want = cmd.tau + pd
        dt = (self.dt if self.last_write is None else
              min(self.settings.command_timeout, max(now - self.last_write, 0.0)))
        torque = self.safety.filter(want, low, self.tau_lo, self.tau_hi, self.lo, self.hi, dt)
        # If PD itself exceeds the allowed net torque, use the limited torque
        # directly on those joints. The limit then also holds at the wire output.
        limited = ~np.isclose(want, torque, rtol=0.0, atol=1e-7)
        return LowCmd(cmd.q, cmd.dq, np.where(limited, torque, cmd.tau),
                      np.where(limited, 0.0, cmd.kp), np.where(limited, 0.0, cmd.kd))

    def fold(self, cmd, low, alpha):
        """纯位置输出：把（已限幅的）净力矩折进位置目标，tau 置零。"""
        net = cmd.tau + cmd.kp * (cmd.q - low.q) + cmd.kd * (cmd.dq - low.dq)
        servo = self.servo
        if alpha < 1.0:
            # Preserve the standing PD gains and fade in WBC gains and lead during handoff.
            # If a standing kp is zero, use the WBC kp to encode torque on that joint.
            stand_kp = np.where(self.kp > 0.0, self.kp, servo.kp)
            servo = replace(servo, kp=(1.0 - alpha) * stand_kp + alpha * servo.kp,
                            kd=(1.0 - alpha) * self.kd + alpha * servo.kd,
                            lead_s=alpha * servo.lead_s)
        q_des = servo.target(net, low.q, low.dq)
        return LowCmd(np.clip(q_des, self.lo, self.hi), np.zeros(29),
                      np.zeros(29), servo.kp, servo.kd)

    def tick(self, keys):
        low = self.iface.latest()
        self.low = low
        now = time.perf_counter()
        self.tick_period = 0.0 if self.last_tick_at is None else now - self.last_tick_at
        self.last_tick_at = now
        # A missed series of ticks can starve the worker before the watchdog
        # expires, even if the gap itself is shorter than command_timeout.
        if self.tick_period >= 3.0 * self.dt:
            self.last_stall_at = now
            self.last_stall_ms = self.tick_period * 1000.0
        events = self.events(low, keys)
        if "quit" in events or "stop" in events:
            self.transition(Stage.STOP, "操作员停止")
            return low
        if self.stage is Stage.LISTEN:
            if "prepare" in events:
                if not self.worker.is_alive():
                    raise RuntimeError("WBC 计算进程已退出")
                self.prepare(low, now)
            return low
        reason = self.check(low, now)
        if reason:
            raise RuntimeError(reason)
        if not self.worker.is_alive():
            raise RuntimeError("WBC 计算进程已退出")

        elapsed = max(0.0, now - self.since)
        alpha = 0.0
        stand_q = self.stand
        stand_ff = self.stand_ff
        if self.stage is Stage.PREPARE:
            weight = ease(elapsed / self.settings.stand_seconds)
            stand_q = self.start_q + weight * (self.stand - self.start_q)
            # 重力前馈不跟随位置插值缓起：它补偿的是站立姿态的重力，起步瞬间
            # 缺这一项会让膝关节立即下沉、CoM 越过脚尖后持续前倾。
            errors = np.abs(low.q - self.stand)
            speeds = np.abs(low.dq)
            near = (np.max(errors) <= self.settings.ready_joint_error
                    and np.max(speeds) <= self.settings.ready_joint_speed)
            if weight >= 1.0 and near:
                self.stable_since = now if self.stable_since is None else self.stable_since
                if now - self.stable_since >= 0.25:
                    self.transition(Stage.READY, "空格或 R2+A 启动 WBC")
            else:
                self.stable_since = None
            if self.stage is Stage.PREPARE and elapsed > self.settings.stand_timeout:
                worst_q, worst_dq = int(np.argmax(errors)), int(np.argmax(speeds))
                raise RuntimeError(
                    f"准备站姿超时 · 最大角度误差 {self.joint_names[worst_q]} "
                    f"{errors[worst_q]:.3f} rad（阈值 {self.settings.ready_joint_error:.3f}） · "
                    f"最大速度 {self.joint_names[worst_dq]} "
                    f"{speeds[worst_dq]:.3f} rad/s（阈值 {self.settings.ready_joint_speed:.3f}）"
                )
        elif self.stage is Stage.READY and "start" in events:
            self.transition(Stage.WAIT_WBC)
            elapsed = 0.0

        take_wbc = self.stage in (Stage.WAIT_WBC, Stage.HANDOFF, Stage.ACTIVE)
        if take_wbc:
            if "hold" in events:
                self.hold = True
            put_latest(self.inbox, Work(low, self.stage is Stage.ACTIVE, self.hold))
            result = take_latest(self.outbox)
            if result is not None:
                self.solution = result
                if result.failures >= 3:
                    raise RuntimeError("WBC 连续 3 次求解失败")
                if (not isinstance(result.tau, np.ndarray) or result.tau.shape != (29,)
                        or not np.all(np.isfinite(result.tau))):
                    raise RuntimeError("WBC 输出无效")
            solution = self.solution
            now = time.perf_counter()
            expired = self.solution_expired(now)
            if self.stage is Stage.WAIT_WBC:
                if expired is None and solution.failures == 0:
                    self.transition(Stage.HANDOFF)
                    if result is None:
                        return low
                elif elapsed > self.settings.wbc_start_timeout:
                    raise RuntimeError("等待首个 WBC 解超时")
            elif expired is not None:
                raise RuntimeError(expired)
            elif result is None:
                # 没有新解：力矩模式保持上一条命令即可；位控模式不能停发——
                # LowCmd 一旦停更，伺服会拿旧 q_des 对当前 q/dq 继续出力，
                # 差值正比于 kp*Δq + kd*Δdq（kd 大时一秒就是几十 Nm）。
                # 用当前状态把“保持的力矩”重新折成位置目标，保持频率回到控制频率。
                if self.servo is None or self.stage is not Stage.ACTIVE:
                    return low
                alpha = 1.0
            elif self.stage is Stage.HANDOFF:
                alpha = ease(elapsed / self.settings.handoff_seconds)
                if alpha >= 1.0:
                    self.transition(Stage.ACTIVE, self.source.kind)
            else:
                alpha = 1.0

        tau = (1.0 - alpha) * stand_ff
        if alpha > 0:
            tau = tau + alpha * self.solution.tau[self.order]
        cmd = LowCmd(stand_q, np.zeros(29), tau, (1.0 - alpha) * self.kp,
                     (1.0 - alpha) * self.kd + alpha * self.wbc_kd)
        cmd = self.limit(cmd, low, now)
        if self.servo is not None:
            cmd = self.fold(cmd, low, alpha)
        self.write(cmd)
        return low

    def solution_expired(self, now):
        if self.solution is None:
            return "等待 WBC 解"
        age = now - self.solution.created
        input_age = now - self.solution.state_stamp
        if age > self.settings.command_timeout:
            reason = (f"命令 {age * 1000:.0f} ms 未更新（阈值 "
                      f"{self.settings.command_timeout * 1000:.0f} ms） · "
                      f"最近一份解的 QP {self.solution.qp_seconds * 1000:.1f} ms · "
                      f"主循环间隔 {self.tick_period * 1000:.1f} ms")
            # Include the preceding gap if it overlapped the age of the held result.
            if self.last_stall_at >= self.solution.created:
                reason += f" · 近期主循环曾间隔 {self.last_stall_ms:.1f} ms"
            return reason
        if input_age > self.settings.state_timeout:
            return f"WBC 解所用状态已过期（{input_age * 1000:.1f} ms）"
        return None

    def close(self):
        try:
            if self.armed:
                deadline = time.perf_counter()
                end = deadline + self.settings.stop_seconds
                while time.perf_counter() < end:
                    try:
                        self.write(self.damping())
                    except Exception as exc:
                        print(f"[DDS] 阻尼命令发送失败 · {exc}", file=sys.stderr)
                        break
                    deadline = wait_tick(deadline, self.dt)
        finally:
            self.iface.close()


def run(profile, settings, source, log_dir, log_every, *, sim_knee_guard=True):
    robot = RobotModel(leg_gain_scale=3.0)
    ctx = mp.get_context("spawn")
    inbox, outbox = ctx.Queue(maxsize=1), ctx.Queue(maxsize=1)
    inbox.cancel_join_thread()
    outbox.cancel_join_thread()
    ready, stop = ctx.Event(), ctx.Event()
    worker = ctx.Process(target=solve_in_worker,
                         args=(inbox, outbox, ready, stop, settings, source),
                         kwargs={"knee_guard": profile.target == "sim" and sim_knee_guard},
                         name="g1-wbc")
    active = DdsSession(profile, settings, robot, inbox, outbox, worker, source)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{profile.target}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.jsonl"
    requested_stop = False

    def request_stop(_signum, _frame):
        nonlocal requested_stop
        requested_stop = True

    previous_int = signal.signal(signal.SIGINT, request_stop)
    previous_term = signal.signal(signal.SIGTERM, request_stop)
    try:
        worker.start()
        wait_until = time.perf_counter() + 10.0
        while not ready.wait(0.05):
            if requested_stop:
                return 0
            if not worker.is_alive() or time.perf_counter() > wait_until:
                raise RuntimeError("WBC 计算进程启动失败")
        with path.open("x", encoding="utf-8") as log, keyboard() as read_keys:
            active.iface.connect()
            active.iface.watch_publishers()
            active.transition(Stage.LISTEN, f"{profile.net}/domain {profile.domain} {profile.prefix}")
            print("[DDS] s 准备 · 空格启动 · h 保持 · Esc 停止 · q 退出", flush=True)
            print(f"[DDS] 日志 {path}", flush=True)
            deadline = last_tick = time.perf_counter()
            count = 0
            last_stage = None
            while True:
                keys = {"quit"} if requested_stop else read_keys()
                low = None
                try:
                    low = active.tick(keys)
                except Exception as exc:
                    low = active.low
                    active.transition(Stage.FAULT, str(exc))
                now = time.perf_counter()
                if count % log_every == 0 or active.stage != last_stage:
                    result = active.solution
                    command = active.last_command
                    log.write(json.dumps(dict(
                        state=active.stage.value, reason=active.reason, t=now,
                        actual_period_ms=(now - last_tick) * 1000,
                        lowcmd_period_ms=active.lowcmd_period_ms,
                        state_age_ms=None if low is None else (now - low.stamp) * 1000,
                        mode_machine=None if low is None else low.mode_machine,
                        qp_ms=None if result is None else result.qp_seconds * 1000,
                        cmd_age_ms=None if result is None else (now - result.created) * 1000,
                        wbc_state_age_ms=None if result is None else (now - result.state_stamp) * 1000,
                        wbc_observation=None if result is None else result.observation,
                        wbc_failures=None if result is None else result.failures,
                        limited=active.safety.limited_joints, published=active.published,
                        joint_names=active.joint_names if last_stage is None else None,
                        lowstate_tick=None if low is None else low.tick,
                        q=None if low is None else low.q.tolist(),
                        dq=None if low is None else low.dq.tolist(),
                        imu_quat=None if low is None else low.quat.tolist(),
                        tau_est=None if low is None else low.tau_est.tolist(),
                        wbc_tau=(None if result is None or not isinstance(result.tau, np.ndarray)
                                 or result.tau.shape != (29,)
                                 else result.tau[active.order].tolist()),
                        last_command_time=active.last_write,
                        # Before the legacy machine=0 PD-only wire conversion.
                        last_command=None if command is None else {
                            key: getattr(command, key).tolist()
                            for key in ("q", "dq", "tau", "kp", "kd")
                        },
                    ), ensure_ascii=False) + "\n")
                    last_stage = active.stage
                last_tick = now
                count += 1
                if active.stage in (Stage.STOP, Stage.FAULT):
                    return int(active.stage is Stage.FAULT)
                deadline = wait_tick(deadline, active.dt)
    finally:
        stop.set()
        try:
            active.close()
        finally:
            if worker.pid is not None:
                worker.join(0.5)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(1)
            inbox.close()
            outbox.close()
            signal.signal(signal.SIGINT, previous_int)
            signal.signal(signal.SIGTERM, previous_term)


def main(argv=None):
    parser = argparse.ArgumentParser(description="WBC DDS 控制 · MuJoCo / G1")
    parser.add_argument("--target", choices=("sim", "g1"), default="sim")
    parser.add_argument("--source", choices=("hold", "recording", "pico"), default="hold")
    parser.add_argument("--net")
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--hz", type=float, help="状态检查和 PD 发包频率，WBC 阶段按新解发送")
    parser.add_argument("--config")
    parser.add_argument("--log-dir", type=Path, default=Path("logs/dds"))
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--recording", default=Sources.recording)
    parser.add_argument("--recording-speed", type=float, default=Sources.recording_speed,
                        help="录制和起步过渡的播放倍率，例如 0.2 为五分之一速度")
    parser.add_argument("--bandwidth", type=float, default=Sources.bandwidth)
    parser.add_argument("--control-every", type=int, default=1)
    parser.add_argument("--no-sim-knee-guard", action="store_true",
                        help="仅用于仿真 A/B 对照，关闭 WBC 膝关节预测约束")
    parser.add_argument("--pico-host", default=Sources.pico_host)
    parser.add_argument("--port", type=int, default=2233)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--no-rotation", action="store_true")
    parser.add_argument("--servo", choices=("torque", "fold", "lead"),
                        default=None,
                        help="纯位置输出：力矩折进 LowCmd 位置目标（lead 补偿半拍，推荐）")
    parser.add_argument("--manual-servo-gains", action="store_true",
                        help="位控使用 TOML 中的 manual_servo_kp 和 manual_servo_kd")
    parser.add_argument("--servo-offset", type=float, default=None,
                        help="满力矩对应的位置偏差 [rad]（越小越硬）")
    parser.add_argument("--servo-kd", choices=("fixed", "model"), default=None,
                        help="位控阻尼模式：fixed 使用固定阻尼，model 按模型阻尼比")
    parser.add_argument("--servo-kd-scale", type=float, default=None)
    args = parser.parse_args(argv)
    if args.target == "g1" and not args.net:
        parser.error("真机须用 --net 指定有线网卡")
    if not math.isfinite(args.recording_speed) or args.recording_speed <= 0:
        parser.error("--recording-speed 必须是有限正数")
    if args.source != "recording" and args.recording_speed != Sources.recording_speed:
        parser.error("--recording-speed 仅用于 --source recording")
    if (min(args.log_every, args.control_every) < 1 or not 1 <= args.port <= 65535
            or not math.isfinite(args.yaw) or not math.isfinite(args.scale) or args.scale <= 0
            or not math.isfinite(args.bandwidth) or args.bandwidth <= 0):
        parser.error("日志／求解间隔、PICO 端口、尺度和滤波带宽不合法")
    try:
        settings = read_settings(args.config, hz=args.hz, servo=args.servo,
                                 manual_servo_gains=args.manual_servo_gains,
                                 servo_offset=args.servo_offset,
                                 servo_kd=args.servo_kd,
                                 servo_kd_scale=args.servo_kd_scale)
        if args.control_every / settings.hz >= settings.command_timeout:
            raise ValueError("WBC 求解间隔必须小于命令超时")
        profile = DdsProfile(args.target, args.net or "lo", args.domain)
        source = Sources(args.source, args.recording, args.bandwidth, args.control_every,
                         args.pico_host, args.port, args.scale, args.yaw, not args.no_rotation,
                         recording_speed=args.recording_speed)
        return run(profile, settings, source, args.log_dir, args.log_every,
                   sim_knee_guard=not args.no_sim_knee_guard)
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"[DDS] {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
