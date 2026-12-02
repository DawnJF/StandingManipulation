"""MuJoCo DDS plant. It only subscribes/publishes on the sim topic namespace."""
import argparse
from contextlib import nullcontext
import os
import sys
import time

import mujoco
import numpy as np

from ..model import RobotModel
from ..plant import MujocoPlant
from .dds import DdsProfile, G1_29_MODE, LoopbackDDS, PR_MODE, wait_tick
from .hardware import model_to_hw_index
from .settings import read_settings


def _decode_command(msg, crc):
    if (msg.mode_machine != G1_29_MODE or msg.mode_pr != PR_MODE
            or len(msg.motor_cmd) != 35 or msg.crc != crc.Crc(msg)):
        return None
    motors = msg.motor_cmd[:29]
    values = np.array([[m.q, m.dq, m.tau, m.kp, m.kd] for m in motors])
    modes = np.array([m.mode for m in motors])
    if (not np.all(np.isfinite(values)) or np.any(values[:, 3:] < 0)
            or not np.isin(modes, [0, 1]).all()):
        return None
    return values, modes == 1


def simulate(profile, settings, viewer_enabled=True):
    from cyclonedds.internal import InvalidSample
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    robot = RobotModel(leg_gain_scale=3.0)
    # Reuse MuJoCo's extraction of encoder and IMU values; only this process sees MjData.
    plant = MujocoPlant(robot)
    hw_order = model_to_hw_index(robot.body_joint_names)
    act = robot.body_act_ids[hw_order]
    model, data = robot.model, robot.data
    model.actuator_gainprm[act] = 0.0
    model.actuator_gainprm[act, 0] = 1.0
    model.actuator_biasprm[act] = 0.0
    model.actuator_ctrllimited[act] = 0
    data.ctrl[act] = 0.0
    data.ctrl[robot.finger_act_ids] = robot.finger_ctrl
    mujoco.mj_forward(model, data)

    dds = LoopbackDDS(profile.domain)
    reader = writer = None
    try:
        reader = dds.reader(profile.lowcmd, LowCmd_)
        writer = dds.writer(profile.lowstate, LowState_)
        crc = CRC()
        state = unitree_hg_msg_dds__LowState_()
        state.mode_machine, state.mode_pr = G1_29_MODE, PR_MODE
        state.imu_state.accelerometer = [0.0, 0.0, 9.81]  # estimator uses quaternion and gyro
        state.imu_state.temperature = 30
        for motor in state.motor_state[:29]:
            motor.temperature = [30, 30]
        command = None
        command_time = float("-inf")
        started = False
        mode = "waiting"
        tick = 0
        dt = plant.dt
        if viewer_enabled:
            if sys.platform == "darwin" and "MJPYTHON_BIN" not in os.environ:
                raise RuntimeError(
                    "macOS 的 MuJoCo 被动查看器必须用 mjpython 启动："
                    "mjpython -m g1_wbc.deploy.sim --net lo --domain 0"
                    "（或加 --headless 不开窗口）")
            from mujoco import viewer

            window = viewer.launch_passive(model, data)
        else:
            window = nullcontext(None)
        print(f"[DDS sim] {profile.net}/domain {profile.domain} {profile.prefix} · 等待控制命令", flush=True)
        with window as gui:
            deadline = time.perf_counter()
            while gui is None or gui.is_running():
                now = time.perf_counter()
                for message in reader.take(1):
                    if isinstance(message, InvalidSample):
                        continue
                    command = _decode_command(message, crc)
                    if command is not None:
                        command_time = now
                        started = True
                sample = plant._sensor_sample()
                q, dq = sample.q[hw_order], sample.dq[hw_order]
                state.tick = tick
                state.imu_state.quaternion = sample.quat.tolist()
                state.imu_state.gyroscope = sample.gyro.tolist()
                for i, motor in enumerate(state.motor_state[:29]):
                    motor.q, motor.dq = float(q[i]), float(dq[i])
                    motor.tau_est = float(data.actuator_force[act[i]])
                # 物理仍按 500 Hz 步进，状态按 250 Hz 发布：控制侧只读 250 Hz，
                # 减半 DDS 报文与接收线程的 GIL 抢占，避免主循环百毫秒级抖动。
                if tick % 2 == 0:
                    state.crc = crc.Crc(state)
                    writer.write(state)
                if started:
                    if command is not None and now - command_time <= settings.sim_command_timeout:
                        (goal, goal_vel, ff, kp, kd), enabled = command[0].T, command[1]
                        tau = np.where(enabled, ff + kp * (goal - q) + kd * (goal_vel - dq), 0.0)
                        new_mode = "tracking"
                    else:
                        tau = -settings.stop_kd * dq
                        new_mode = "damping"
                    if new_mode != mode:
                        print(f"[DDS sim] {new_mode}", flush=True)
                        mode = new_mode
                    data.ctrl[act] = np.clip(tau, *model.actuator_forcerange[act].T)
                    plant.step()
                # 查看器渲染会阻塞仿真线程：30 Hz 足够看懂动作，又不会把 500 Hz 物理拖垮。
                if gui is not None and tick % 17 == 0:
                    gui.sync()
                tick = (tick + 1) & 0xffffffff
                deadline = wait_tick(deadline, dt)
    finally:
        reader = writer = None
        dds.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Unitree G1 MuJoCo DDS 仿真")
    parser.add_argument("--net", default="lo")
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--config")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args(argv)
    try:
        simulate(DdsProfile("sim", args.net, args.domain), read_settings(args.config), not args.headless)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"[DDS sim] {exc}\n")


if __name__ == "__main__":
    main()
