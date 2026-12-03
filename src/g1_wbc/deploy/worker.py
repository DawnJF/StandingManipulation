"""WBC worker process. No DDS entities or motor publishers live here."""
from dataclasses import dataclass, replace
from queue import Empty, Full
import signal
import time

import numpy as np

from .. import config
from ..command.pico import PicoJsonStream, PicoRetarget
from ..command.streams import CommandFrame, StartupApproach
from ..control.controller import WbcController
from ..model import RobotModel
from ..pico_live import PicoReceiver, PicoTeleop, _basis
from ..pipeline import make_posture, make_reference
from ..runner import control_step
from .hardware import LowState
from .plant import G1Plant


@dataclass(frozen=True)
class Sources:
    kind: str = "hold"
    recording: str = str(config.PICO_JSON)
    bandwidth: float = config.CAUSAL_REF_OMEGA
    control_every: int = 1
    pico_host: str = "127.0.0.1"
    port: int = 2233
    scale: float = 1.0
    yaw: float = 0.0
    use_rotation: bool = True
    recording_speed: float = 1.0


@dataclass(frozen=True)
class Work:
    low: LowState
    use_source: bool
    hold: bool


@dataclass(frozen=True)
class Solution:
    tau: np.ndarray
    state_stamp: float
    created: float
    qp_seconds: float
    failures: int
    observation: dict


def put_latest(mailbox, value):
    try:
        mailbox.put_nowait(value)
    except Full:
        try:
            mailbox.get_nowait()
        except Empty:
            return
        try:
            mailbox.put_nowait(value)
        except Full:
            pass


def take_latest(mailbox):
    latest = None
    # Keep each sender cycle bounded. The mailbox has capacity one.
    for _ in range(2):
        try:
            latest = mailbox.get_nowait()
        except Empty:
            break
    return latest


def pose_frame(plant, state):
    hands = plant.hand_poses()
    lp, lq = hands["left_hand"]
    rp, rq = hands["right_hand"]
    return CommandFrame(0.0, lp, lq, rp, rq, base_z=float(state.base_pos[2]))


class DeploymentStream:
    """Hold one target, or advance the active source once the handoff is complete."""

    def __init__(self, initial, recording=None, teleop=None, receiver=None, *, recording_speed=1.0):
        self.frame = initial
        self.recording = recording
        self.recording_speed = recording_speed
        self.teleop = teleop
        self.receiver = receiver
        self.enabled = False
        self.hold = False
        self._start = None
        self._need_release = True
        self._generation = None

    def update(self, t):
        if self.hold or not self.enabled:
            return replace(self.frame, t=t)
        if self._start is None:
            self._start = t
        if self.recording is not None:
            recording_t = (t - self._start) * self.recording_speed
            if recording_t >= self.recording.duration:
                self.hold = True
            self.frame = self.recording.update(min(recording_t, self.recording.duration))
        elif self.teleop is not None:
            snap = self.receiver.latest()
            if snap is None or snap["generation"] != self._generation:
                self.teleop.engaged = False
                self.teleop._anchor = None
                self.teleop._prev_a = False
                self._need_release = True
                self._generation = None if snap is None else snap["generation"]
            if snap is not None:
                if self._need_release:
                    self._need_release = bool(snap["buttons"]["a"])
                else:
                    targets = self.teleop.target(snap)
                    if self.teleop.engaged:
                        lp, lq = targets["left_hand"]
                        rp, rq = targets["right_hand"]
                        self.frame = replace(self.frame, left_pos=lp, left_quat=lq,
                                             right_pos=rp, right_quat=rq)
        return replace(self.frame, t=t)


def solve_in_worker(inbox, outbox, ready, stop, settings, source, *, knee_guard=False):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    inbox.cancel_join_thread()
    outbox.cancel_join_thread()
    robot = RobotModel(leg_gain_scale=3.0)
    plant = G1Plant(robot, None, control_hz=settings.hz)
    controller = WbcController(robot, robot.q_target, control_every=source.control_every,
                               knee_guard=knee_guard)
    reference = make_reference(source.bandwidth)
    recording = teleop = receiver = posture = stream = None
    try:
        if source.kind == "recording":
            recording = PicoJsonStream(source.recording, PicoRetarget.from_robot(robot))
            speed = source.recording_speed
            print(f"[DDS] 录制 {recording.path.name} · {speed:g}× · "
                  f"有效帧率 {recording.fps * speed:g} Hz · "
                  f"起步 {config.CAUSAL_APPROACH_S / speed:g} s + "
                  f"停留 {config.CAUSAL_HOLD_S / speed:g} s", flush=True)
        elif source.kind == "pico":
            receiver = PicoReceiver(host=source.pico_host, port=source.port)
            receiver.start()
            teleop = PicoTeleop(robot, _basis(source.yaw), scale=source.scale,
                                use_rotation=source.use_rotation, hand_fn=plant.hand_poses)
        ready.set()
        last_at = 0.0
        failures = 0
        while not stop.is_set():
            try:
                request = inbox.get(timeout=0.05)
            except Empty:
                continue
            tick_start = time.perf_counter()
            low = request.low
            if tick_start - low.stamp > settings.state_timeout:
                continue
            if posture is None:
                state = plant.reset_observation(low)
                frame = pose_frame(plant, state)
                approach = None if recording is None else StartupApproach(
                    recording, frame.left_pos, frame.left_quat, frame.right_pos,
                    frame.right_quat, frame.base_z,
                    approach_s=config.CAUSAL_APPROACH_S, hold_s=config.CAUSAL_HOLD_S,
                )
                stream = DeploymentStream(frame, approach, teleop, receiver,
                                          recording_speed=source.recording_speed)
                posture = make_posture(robot, state=state, polygon=plant.support_polygon())
                posture.reset(state)
                reference.reset(plant.hand_poses())
                controller.posture = state.qpos[robot.body_qpos_adr].copy()
                controller.reset(state)
                t0 = tick_start
                last_at = tick_start - plant.dt
            stream.enabled = request.use_source
            stream.hold |= request.hold
            sample_dt = low.stamp - plant._low.stamp
            dt = max(1e-6, min(tick_start - last_at, settings.command_timeout))
            last_at = tick_start
            solve_now = controller._tick % controller.control_every == 0
            _, _, state, _, tau = control_step(
                tick_start - t0, dt, stream, reference, posture, controller,
                lambda: plant.observe(low, sample_dt if sample_dt > 0 else plant.dt),
            )
            # A skipped solve must not refresh the age of an old computation.
            if solve_now:
                failures = failures + 1 if controller.status == "failed" else 0
                observation = dict(
                    base_pos=state.base_pos.tolist(),
                    com=state.com.tolist(),
                    foot_contact=state.foot_contact.tolist(),
                    knee_guard=controller.wbc.last_info.get("knee_guard"),
                )
                put_latest(outbox, Solution(tau, low.stamp, time.perf_counter(),
                                            controller.solve_time, failures, observation))
    finally:
        if receiver is not None:
            receiver.close()
