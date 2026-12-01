"""PICO 手柄实时遥操作 G1：TCP 接收 + 因果流式 WBC。

数据链路：PICO OpenXR app --(TCP, adb reverse)--> 本机 2233 端口。
报文与 pico_tele_openxr 的 send_action 一致：
    ms:lx,ly,lz,lqx,lqy,lqz,lqw,ltrigger,
       rx,ry,rz,rqx,rqy,rqz,rqw,rtrigger,
       left_x,left_y,right_a,right_b

用法：
    adb reverse tcp:2233 tcp:2233
    PYTHONPATH=src mjpython -m g1_wbc.pico_live --monitor   # 只看手柄位置
    PYTHONPATH=src mjpython -m g1_wbc.pico_live             # G1 双手跟随（WBC）

按 A 键接管/释放。接管后手柄相对位置映射到机器人双手目标上；控制器走与
bench 完全相同的因果链路（命令流 -> 因果参考 -> WBC -> plant）。
"""

import argparse
import os
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import config
from .command.streams import CommandFrame, CommandStream
from .control.controller import WbcController
from .eval.metrics import compute
from .pipeline import build_runner, make_posture, make_reference
from .runner import RealtimeRunner
from .scene import Scene
from .utils import mat_to_quat, quat_to_mat

HANDS = ("left_hand", "right_hand")
SIDES = {"left_hand": "left", "right_hand": "right"}

# 手柄 grip 位姿原点在掌心附近；机器人手 site 在掌根（腕偏航关节前 4.15 cm），
# 指根在 11.9 cm 处，掌心再往前约 4 cm。遥操作按掌心对齐而不是按腕部 site 对齐。
HAND_CENTER_OFFSET = np.array([0.04, 0.0, 0.0])


def _basis(yaw_deg=0.0):
    """OpenXR LOCAL (y 上, -z 前) -> MuJoCo (z 上, x 前)。"""
    m = np.array(
        [
            [0.0, 0.0, -1.0],  # robot x = -pico z
            [-1.0, 0.0, 0.0],  # robot y = -pico x
            [0.0, 1.0, 0.0],   # robot z =  pico y
        ]
    )
    if abs(yaw_deg) > 1e-9:
        c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
        m = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ m
    return m


def _rot_to_robot(rot_mat, basis):
    return basis @ rot_mat @ basis.T


class PicoReceiver:
    """监听 2233 端口，缓存最新一帧手柄位姿。"""

    def __init__(self, host="0.0.0.0", port=2233):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(4)
        self._sock.settimeout(0.2)
        self._lock = threading.Lock()
        self._snap = None
        self._count = 0
        self._last_recv = 0.0
        self._client_addr = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def close(self):
        self._running = False
        try:
            self._sock.close()
        except OSError:
            pass

    def _loop(self):
        client = None
        buf = b""
        while self._running:
            if client is None:
                try:
                    client, addr = self._sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                client.settimeout(0.5)
                buf = b""
                self._client_addr = f"{addr[0]}:{addr[1]}"
                print(f"[PICO] 客户端已连接 {self._client_addr}", flush=True)
            try:
                chunk = client.recv(8192)
                if not chunk:
                    raise ConnectionError("closed")
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        self._handle(line)
            except socket.timeout:
                continue
            except OSError:
                print("[PICO] 客户端断开，等待重连 ...", flush=True)
                try:
                    client.close()
                except OSError:
                    pass
                client = None
                self._client_addr = None

    def _handle(self, line: bytes):
        text = line.decode("utf-8", "ignore").strip().rstrip(",")
        if ":" not in text:
            return
        stamp_text, payload = text.split(":", 1)
        parts = payload.split(",")
        if len(parts) != 20:
            return
        try:
            v = [float(x) for x in parts]
            stamp = int(stamp_text)
        except ValueError:
            return
        snap = {
            "stamp": stamp,
            "left": (np.array(v[0:3]), np.array(v[3:7])),   # pos, quat(xyzw)
            "right": (np.array(v[8:11]), np.array(v[11:15])),
            "left_trigger": v[7],
            "right_trigger": v[15],
            "buttons": {"x": v[16], "y": v[17], "a": v[18], "b": v[19]},
            "recv_t": time.perf_counter(),
        }
        with self._lock:
            self._snap = snap
            self._count += 1
            self._last_recv = snap["recv_t"]

    def latest(self):
        with self._lock:
            snap = self._snap
        if snap is None or time.perf_counter() - snap["recv_t"] > 0.5:
            return None
        return snap

    @property
    def count(self):
        with self._lock:
            return self._count

    @property
    def client_addr(self):
        return self._client_addr


class PicoTeleop:
    def __init__(self, robot, basis, scale=1.0, use_rotation=True, hand_fn=None):
        self.robot = robot
        self.basis = basis
        self.scale = scale
        self.use_rotation = use_rotation
        self.engaged = False
        self._prev_a = False
        self._anchor = None
        self._hand_fn = hand_fn or self._sim_hand

    def _sim_hand(self):
        r, d = self.robot, self.robot.data
        return {key: (d.site_xpos[r.site_ids[key]].copy(), r.site_quat(key))
                for key in HANDS}

    def _robot_hand(self, key):
        return self._hand_fn()[key]

    def _robot_hand_center(self, key):
        pos, quat = self._robot_hand(key)
        return pos + quat_to_mat(quat) @ HAND_CENTER_OFFSET

    def hold_targets(self):
        return {key: self._robot_hand(key) for key in HANDS}

    def _make_anchor(self, snap):
        self._anchor = {}
        for key in HANDS:
            pico_pos, pico_quat = snap[SIDES[key]]
            _, robot_quat = self._robot_hand(key)
            self._anchor[key] = {
                "pico_pos": pico_pos.copy(),
                "pico_quat": pico_quat.copy(),
                "robot_pos": self._robot_hand_center(key),
                "robot_quat": robot_quat,
            }

    def _map(self, key, snap):
        pico_pos, pico_quat = snap[SIDES[key]]
        a = self._anchor[key]
        delta = self.basis @ (pico_pos - a["pico_pos"]) * self.scale
        target_pos = a["robot_pos"] + delta
        if self.use_rotation:
            r_pico = quat_to_mat(np.array([pico_quat[3], pico_quat[0],
                                           pico_quat[1], pico_quat[2]]))
            r_ref = quat_to_mat(np.array([a["pico_quat"][3], a["pico_quat"][0],
                                          a["pico_quat"][1], a["pico_quat"][2]]))
            r_target = (_rot_to_robot(r_pico @ r_ref.T, self.basis)
                        @ quat_to_mat(a["robot_quat"]))
            target_quat = mat_to_quat(r_target)
        else:
            target_quat = a["robot_quat"]
            r_target = quat_to_mat(target_quat)
        target_pos = target_pos - r_target @ HAND_CENTER_OFFSET
        return target_pos, target_quat

    def target(self, snap):
        if snap is None:
            return self.hold_targets()
        a_pressed = bool(snap["buttons"]["a"])
        if a_pressed and not self._prev_a:
            if self.engaged:
                self.engaged = False
                self._anchor = None
                print("\n[PICO] 已释放，机器人保持当前目标", flush=True)
            elif self._fresh(snap):
                self._make_anchor(snap)
                self.engaged = True
                print("\n[PICO] 已接管：双手跟随手柄（按 A 释放）", flush=True)
        self._prev_a = a_pressed
        if not self.engaged:
            return self.hold_targets()
        if not self._fresh(snap):
            print("[PICO] 数据超时，暂停更新", flush=True)
            return self.hold_targets()
        return {key: self._map(key, snap) for key in HANDS}

    @staticmethod
    def _fresh(snap):
        return time.perf_counter() - snap["recv_t"] <= 0.5


class TeleopStream(CommandStream):
    """把 PICO 手柄快照包装成因果命令流（无限时长）。"""

    def __init__(self, teleop, receiver, base_z):
        self.teleop = teleop
        self.receiver = receiver
        self.base_z = float(base_z)

    @property
    def duration(self) -> float:
        return float("inf")

    @property
    def finished(self) -> bool:
        return False

    def update(self, t: float) -> CommandFrame:
        targets = self.teleop.target(self.receiver.latest())
        (lp, lq), (rp, rq) = targets["left_hand"], targets["right_hand"]
        return CommandFrame(
            t=float(t), left_pos=lp.copy(), left_quat=lq.copy(),
            right_pos=rp.copy(), right_quat=rq.copy(),
            base_z=self.base_z, torso_pitch=None)


def _ensure_viewer_runtime(module="g1_wbc.pico_live"):
    if sys.platform != "darwin":
        return True
    import mujoco.viewer
    if getattr(mujoco.viewer, "_MJPYTHON", None) is not None:
        return True
    mjpython = Path(sys.executable).with_name("mjpython")
    if not mjpython.exists():
        return False
    env = dict(os.environ)
    clt_bin = Path("/Library/Developer/CommandLineTools/usr/bin")
    if (clt_bin / "otool").exists():
        env["PATH"] = str(clt_bin) + os.pathsep + env.get("PATH", "")
    print("正在通过 mjpython 启动交互窗口 ...", flush=True)
    os.execvpe(str(mjpython), [str(mjpython), "-m", module, *sys.argv[1:]],
               env)
    return True


def _print_banner(monitor):
    print("\n=== PICO 遥操作（因果流）===", flush=True)
    print("  1) adb reverse tcp:2233 tcp:2233（PC 上执行一次）", flush=True)
    print("  2) 头盔打开 OpenXR_Samples，戴好手柄", flush=True)
    if monitor:
        print("  监控模式：只显示手柄映射后的目标位置，不动机器人。", flush=True)
    else:
        print("  按 A 接管/释放双手。", flush=True)
    print("  关闭窗口即退出。\n", flush=True)


def run_monitor(args, scene, receiver, basis):
    import mujoco
    import mujoco.viewer

    r, d = scene.robot, scene.robot.data
    rp0 = {key: d.site_xpos[r.site_ids[key]].copy()
           + quat_to_mat(r.site_quat(key)) @ HAND_CENTER_OFFSET
           for key in HANDS}
    anchor = None
    last_print = 0.0

    for key in HANDS:
        d.mocap_pos[scene.mocap_ids[key]] = rp0[key]
        d.mocap_quat[scene.mocap_ids[key]] = r.site_quat(key)
    mujoco.mj_forward(r.model, d)

    with mujoco.viewer.launch_passive(r.model, d) as viewer:
        scene.set_camera(viewer.cam)
        while viewer.is_running():
            snap = receiver.latest()
            if snap is not None:
                if anchor is None:
                    anchor = {key: snap[SIDES[key]] for key in HANDS}
                    print("[PICO] 收到数据，开始显示手柄位姿", flush=True)
                for key in HANDS:
                    pico_pos, _ = snap[SIDES[key]]
                    pos = rp0[key] + basis @ (pico_pos - anchor[key][0]) * args.scale
                    pos = np.clip(pos, [-0.25, -0.60, 0.30],
                                  [0.85, 0.60, 1.55])
                    mid = scene.mocap_ids[key]
                    d.mocap_pos[mid] = pos
                    d.mocap_quat[mid] = r.site_quat(key)
                mujoco.mj_forward(r.model, d)
            now = time.perf_counter()
            if now - last_print > 2.0:
                n = receiver.count
                if snap is None:
                    print(f"[PICO] 等待数据 ... 累计 {n} 帧，"
                          f"客户端 {receiver.client_addr}", flush=True)
                elif anchor is not None:
                    lp = snap["left"][0]
                    rp = snap["right"][0]
                    print(f"[PICO] {n} 帧  "
                          f"L=({lp[0]:+.2f},{lp[1]:+.2f},{lp[2]:+.2f}) "
                          f"R=({rp[0]:+.2f},{rp[1]:+.2f},{rp[2]:+.2f})",
                          flush=True)
                last_print = now
            viewer.sync()
            time.sleep(1.0 / 60.0)


def run_follow(args, scene, receiver, basis):
    import mujoco.viewer

    r = scene.robot
    from .plant import MujocoPlant
    plant = MujocoPlant(r)
    plant.reset()
    state = plant.state()
    # 手柄目标锚定到估计手位（与真机遥操作一致），不是仿真真值
    teleop = PicoTeleop(r, basis, scale=args.scale,
                        use_rotation=not args.no_rotation,
                        hand_fn=plant.hand_poses)
    stream = TeleopStream(teleop, receiver, base_z=float(state.base_pos[2]))
    runner = build_runner(
        r, stream, bandwidth=args.bandwidth,
        control_every=args.control_every,
        drive_markers=not args.no_markers,
        sync_dt=1.0 / max(args.viewer_hz, 1.0),
        log_every=10, plant=plant)

    with mujoco.viewer.launch_passive(r.model, r.data) as viewer:
        scene.set_camera(viewer.cam)
        # 用长时限跑；viewer 关闭时 runner 会自行退出
        while viewer.is_running():
            res = runner.run(duration=3600.0, viewer=viewer, pace=True)
            break
    if "t" not in res.log or len(res.log["t"]) == 0:
        return
    m = compute(res, r, action_duration=float(res.log["t"][-1])
                - res.startup_s)
    print(f"[PICO] 结束：{m['duration_s']:.1f} s  "
          f"{'摔倒' if m.get('fell') else '站立'}", flush=True)


def run_real(args, receiver, basis):
    """真机：官方 DDS 低层接口 + 同一份因果链路。

    真机实现全部在 `g1_wbc.deploy`，核心仿真路径不导入它。
    """
    from .deploy import G1Plant, UnitreeG1Interface
    from .model import RobotModel

    r = RobotModel(leg_gain_scale=3.0)
    iface = UnitreeG1Interface(net_interface=args.net,
                               domain_id=args.domain)
    plant = G1Plant(r, iface, control_hz=args.hz)
    plant.reset()
    teleop = PicoTeleop(r, basis, scale=args.scale,
                        use_rotation=not args.no_rotation,
                        hand_fn=plant.hand_poses)
    state = plant.state()
    stream = TeleopStream(teleop, receiver, base_z=float(state.base_pos[2]))
    posture = make_posture(r, state=state, polygon=plant.support_polygon())
    controller = WbcController(r, state.qpos[r.body_qpos_adr].copy(),
                               control_every=args.control_every)
    runner = RealtimeRunner(stream, make_reference(args.bandwidth), posture,
                            controller, plant, log_every=args.log_every)
    if not plant.enable():
        print(f"[G1] 安全层拒绝接管：{plant.safety.reason}", flush=True)
        return
    print(f"[G1] 已接管：{args.hz:.0f} Hz，按 Ctrl-C 退出（退出时零力矩）",
          flush=True)
    try:
        runner.run(duration=3600.0, verbose=True, reset_plant=False)
    finally:
        plant.estop()
        plant.close()
        print("[G1] 已退出并下发零力矩", flush=True)


def main():
    ap = argparse.ArgumentParser(description="PICO 手柄实时遥操作 G1（因果）")
    ap.add_argument("--plant", choices=("sim", "g1"), default="sim",
                    help="sim=MuJoCo；g1=官方 DDS 真机")
    ap.add_argument("--scenario", default="demo")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--yaw", type=float, default=0.0,
                    help="手柄前向相对机器人前向的偏航角（度）")
    ap.add_argument("--monitor", action="store_true")
    ap.add_argument("--no-rotation", action="store_true")
    ap.add_argument("--no-markers", action="store_true")
    ap.add_argument("--bandwidth", type=float,
                    default=config.CAUSAL_REF_OMEGA)
    ap.add_argument("--control-every", type=int, default=None,
                    help="WBC 每 N 拍解一次（sim 默认 2，g1 默认 1）")
    ap.add_argument("--hz", type=float, default=250.0,
                    help="真机控制频率（默认 250 Hz）")
    ap.add_argument("--net", default="", help="真机网口，如 eth0")
    ap.add_argument("--domain", type=int, default=0, help="DDS domain id")
    ap.add_argument("--log-every", type=int, default=2)
    ap.add_argument("--viewer-hz", type=float, default=60.0)
    ap.add_argument("--port", type=int, default=2233)
    args = ap.parse_args()
    args.control_every = (args.control_every
                          or (2 if args.plant == "sim" else 1))

    if args.plant == "g1":
        if args.monitor:
            print("真机模式不支持 --monitor（没有 MuJoCo 窗口）。",
                  file=sys.stderr)
            sys.exit(1)
        receiver = PicoReceiver(port=args.port)
        receiver.start()
        try:
            run_real(args, receiver, _basis(args.yaw))
        except KeyboardInterrupt:
            print("\n已中断。", flush=True)
        finally:
            receiver.close()
        return

    if not _ensure_viewer_runtime():
        print("未找到 mjpython（应与 python 在同一目录）。", file=sys.stderr)
        sys.exit(1)

    _print_banner(args.monitor)
    basis = _basis(args.yaw)
    scene = Scene(args.scenario)
    receiver = PicoReceiver(port=args.port)
    receiver.start()
    try:
        if args.monitor:
            run_monitor(args, scene, receiver, basis)
        else:
            run_follow(args, scene, receiver, basis)
    except KeyboardInterrupt:
        print("\n已退出。")
    finally:
        receiver.close()


if __name__ == "__main__":
    main()
