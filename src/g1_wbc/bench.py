"""因果闭环评估：PICO 50 Hz 流式指令 -> WBC -> MuJoCo，全程不使用未来信息。

用法：
    PYTHONPATH=src python -m g1_wbc.bench
    PYTHONPATH=src python -m g1_wbc.bench --duration 20      # 冒烟
    PYTHONPATH=src python -m g1_wbc.bench --no-rl
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from . import config
from .eval import rl_compare
from .eval.metrics import compute
from .model import RobotModel
from .pipeline import build_runner, pico_pipeline

RESULT_DIR = config.PKG_ROOT / "results"
RL_LOG = config.PKG_ROOT / "data" / "rl" / "bodylog_data_2026-11-26_16-12-24.log"


def evaluate(stream="pico", scenario="pico_stand", duration=None,
             bandwidth=config.CAUSAL_REF_OMEGA, control_every=1,
             drive_markers=False, with_rl=True, verbose=False):
    if stream == "pico":
        robot = RobotModel(leg_gain_scale=3.0)
        inner, stream_obj = pico_pipeline(robot)
        title = "PICO 全身站立（50 Hz 流式）"
        action_duration = stream_obj.duration - stream_obj.offset_s
    else:
        from .scene import Scene
        scene = Scene(scenario)
        robot = scene.robot
        inner = scene.keyframe_stream(fps=50.0)
        stream_obj = scene.startup(inner)
        title = scene.spec.title
        action_duration = scene.duration

    runner = build_runner(robot, stream_obj, bandwidth=bandwidth,
                          control_every=control_every,
                          drive_markers=drive_markers)
    total = stream_obj.duration if duration is None else min(
        float(duration), stream_obj.duration)
    t0 = time.perf_counter()
    res = runner.run(duration=total, viewer=None, verbose=verbose)
    wall = time.perf_counter() - t0

    metrics = compute(res, robot, action_duration)
    metrics["meta"] = {
        "causal": True,
        "stream": stream,
        "scenario": scenario,
        "title": title,
        "bandwidth": float(bandwidth),
        "control_every": int(control_every),
        "startup_s": float(res.startup_s),
        "action_duration_s": float(action_duration),
        "run_duration_s": float(total),
        "wall_time_s": float(wall),
        "realtime_factor": float(total / max(wall, 1e-9)),
        "drive_markers": bool(drive_markers),
    }
    if with_rl and stream == "pico" and RL_LOG.exists():
        metrics["rl"] = rl_compare.rl_metrics(RL_LOG, robot, inner)
    return metrics


def _row(m):
    e = m["hand_pos_err_body_mm"]
    h = m["head_body_pp_mm"]
    b = m["balance"]
    s = m["smoothness"]
    c = m["controller"]
    lat = m["latency"]
    status = ("ok" if not m["fell"]
              else f"FALL({m['fall_reason']})@{m['fall_time_s']:.2f}s")
    return (f"手 body {e['rmse']:6.1f} mm  "
            f"头 pp {h['x']:5.1f}/{h['y']:5.1f}/{h['z']:5.1f} mm  "
            f"margin {b['margin_min_mm']:7.1f} mm  "
            f"drift {b['foot_drift_max_mm']:6.2f} mm  "
            f"acc31 {s['joint_acc_rms_31_75hz']:5.2f}  "
            f"qp {c['qp_failures']:3d}  "
            f"lat {lat['cmd_age_mean_ms']:5.1f} ms  "
            f"rt {m['meta']['realtime_factor']:4.2f}x  {status}")


def main():
    ap = argparse.ArgumentParser(description="因果闭环评估")
    ap.add_argument("--stream", choices=("pico", "keyframes"), default="pico")
    ap.add_argument("--scenario", default="pico_stand",
                    help="keyframes 流使用的场景名")
    ap.add_argument("--duration", type=float, default=None,
                    help="只跑前 N 秒（含起步过渡）")
    ap.add_argument("--bandwidth", type=float, default=config.CAUSAL_REF_OMEGA,
                    help="手部参考二阶滤波带宽 [rad/s]")
    ap.add_argument("--control-every", type=int, default=1,
                    help="WBC 每 N 个物理步解一次（默认 1 = 500 Hz）")
    ap.add_argument("--no-rl", action="store_true", help="不计算 RL 对比")
    ap.add_argument("--markers", action="store_true", help="驱动 viewer 标记")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    m = evaluate(stream=args.stream, scenario=args.scenario,
                 duration=args.duration, bandwidth=args.bandwidth,
                 control_every=args.control_every,
                 drive_markers=args.markers, with_rl=not args.no_rl)
    out = Path(args.out) if args.out else (
        RESULT_DIR / ("pico_stand_causal.json" if args.stream == "pico"
                      else f"{args.scenario}_causal.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=2, ensure_ascii=False))
    print(_row(m))
    if "rl" in m:
        rl_compare.print_report(m["rl"])
    print(f"写入 {out}")


if __name__ == "__main__":
    main()
