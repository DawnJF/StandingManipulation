"""因果实时可视化：50 Hz 指令流 -> 因果参考 -> WBC -> MuJoCo。

用法（macOS 必须用 mjpython 启动窗口）：
    mjpython -m g1_wbc.live                       # PICO 50 Hz 流式回放
    mjpython -m g1_wbc.live --stream keyframes --scenario demo
    mjpython -m g1_wbc.live --loop
    python    -m g1_wbc.live --list               # 列出关键帧场景
    python    -m g1_wbc.live --no-viewer           # 只跑数值
"""

import argparse
import os
import sys
import time
from pathlib import Path

from . import config
from .eval.metrics import compute
from .model import RobotModel
from .pipeline import build_runner, pico_pipeline


def _ensure_viewer_runtime():
    """macOS 上把当前进程切换为 mjpython（Cocoa 事件循环）。"""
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
    os.execvpe(str(mjpython), [str(mjpython), "-m", "g1_wbc.live",
                                *sys.argv[1:]], env)
    return True


def _set_camera(cam):
    cam.lookat[:] = [0.22, 0.0, 0.95]
    cam.distance = 2.6
    cam.azimuth = 125
    cam.elevation = -12


def _print_metrics(m):
    e = m["hand_pos_err_body_mm"]
    h = m["head_body_pp_mm"]
    b = m["balance"]
    print(f"[因果] {m['duration_s']:.1f} s  "
          f"手 body {e['rmse']:.1f} mm  "
          f"头 pp {h['x']:.1f}/{h['y']:.1f}/{h['z']:.1f} mm  "
          f"CoM 裕度 min {b['margin_min_mm']:+.1f} mm  "
          f"足漂移 {b['foot_drift_max_mm']:.2f} mm  "
          f"QP 失败 {m['controller']['qp_failures']}  "
          f"{'摔倒' if m['fell'] else '站立完成'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="G1 因果实时闭环可视化")
    ap.add_argument("--stream", choices=("pico", "keyframes"), default="pico",
                    help="pico=PICO 50 Hz 录制；keyframes=内置关键帧场景")
    ap.add_argument("--scenario", default="demo", help="keyframes 场景名")
    ap.add_argument("--loop", action="store_true", help="循环播放")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="实时节奏倍速（仅 viewer 模式）")
    ap.add_argument("--bandwidth", type=float,
                    default=config.CAUSAL_REF_OMEGA,
                    help="手部参考二阶滤波带宽 [rad/s]")
    ap.add_argument("--control-every", type=int, default=1,
                    help="WBC 每 N 个物理步解一次（默认 1=500 Hz）")
    ap.add_argument("--viewer-hz", type=float, default=60.0,
                    help="窗口刷新率")
    ap.add_argument("--no-viewer", action="store_true", help="只跑数值")
    ap.add_argument("--no-markers", action="store_true",
                    help="不把指令目标画成 mocap 标记")
    ap.add_argument("--list", action="store_true", help="列出关键帧场景")
    args = ap.parse_args()

    if args.list:
        from .definitions import describe_scenarios
        print(describe_scenarios())
        return

    if not args.no_viewer and not _ensure_viewer_runtime():
        print("未找到 mjpython（应与 python 在同一目录）。", file=sys.stderr)
        sys.exit(1)

    if args.stream == "pico":
        robot = RobotModel(leg_gain_scale=3.0)
        inner, stream = pico_pipeline(robot)
        action = stream.duration - stream.offset_s
        print(f"[流] PICO {config.PICO_JSON.name}："
              f"{inner.duration:.1f} s @ {inner.fps:.0f} Hz", flush=True)
    else:
        from .scene import Scene
        scene = Scene(args.scenario)
        robot = scene.robot
        stream = scene.startup(scene.keyframe_stream(fps=50.0))
        action = scene.duration
        print(f"[场景] {scene.spec.key} — {scene.spec.title}", flush=True)

    runner = build_runner(
        robot, stream, bandwidth=args.bandwidth,
        control_every=args.control_every,
        drive_markers=not args.no_markers,
        log_every=1)

    if args.no_viewer:
        res = runner.run(duration=stream.duration, verbose=True)
        _print_metrics(compute(res, robot, action))
        return

    from mujoco import viewer as mjviewer

    with mjviewer.launch_passive(robot.model, robot.data) as viewer:
        _set_camera(viewer.cam)
        while viewer.is_running():
            res = runner.run(duration=stream.duration, viewer=viewer,
                             pace=True, speed=args.speed)
            _print_metrics(compute(res, robot, action))
            if not args.loop:
                while viewer.is_running():
                    time.sleep(0.05)
                break


if __name__ == "__main__":
    main()
