"""Headless A/B harness for the DDS deploy loop.

Spawns `g1_wbc.deploy.sim --headless`, drives `g1_wbc.deploy.run` with scripted
keys (prepare -> start -> quit), and prints the resulting state transitions.

    PYTHONPATH=src python scripts/ab_dds.py --servo fold --servo-kd fixed

背景、判读方法和这次 A/B 的结论见 docs/code-guide/servo.md。
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from g1_wbc.deploy import run as deploy_run
from g1_wbc.deploy.dds import DdsProfile
from g1_wbc.deploy.settings import DeploySettings
from g1_wbc.deploy.worker import Sources


class ScriptedKeys:
    """Return the key set from a wall-clock schedule, once per key."""

    def __init__(self, schedule):
        self.schedule = list(schedule)
        self.sent = set()

    @contextmanager
    def __call__(self):
        def read():
            now = time.perf_counter() - self.t0
            out = set()
            for at, key in self.schedule:
                if now >= at and key not in self.sent:
                    out.add(key)
                    self.sent.add(key)
            return out

        self.t0 = time.perf_counter()
        yield read


def summarize(log_dir):
    import json
    files = sorted(Path(log_dir).glob("*.jsonl"))
    if not files:
        return
    rows = [json.loads(line) for line in files[-1].open()]
    t0 = None
    tilt = []
    for row in rows:
        quat = row.get("imu_quat")
        if quat is None:
            continue
        w, x, y, z = quat
        deg = np.degrees(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)))
        if row["state"] in ("handoff", "wbc") and t0 is None:
            t0 = row["t"]
        if t0 is not None and row["state"] in ("handoff", "wbc"):
            tilt.append((row["t"] - t0, float(deg)))
    fall = next((t for t, a in tilt if a > 10.0), None)
    print(f"[ab] tilt max={max(a for _, a in tilt):.1f} deg  "
          f"t@10deg={'-' if fall is None else f'{fall:.2f}s'}  "
          f"final={rows[-1]['state']} :: {rows[-1]['reason'][:70]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--servo", default="fold")
    ap.add_argument("--servo-kd", default=None)
    ap.add_argument("--servo-offset", type=float, default=None)
    ap.add_argument("--servo-kd-scale", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--command-timeout", type=float, default=0.10,
                    help="放宽命令超时以吸收本机调度抖动（不影响控制律）")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--log-dir", type=Path, default=ROOT / "logs" / "dds-ab")
    args = ap.parse_args()

    tag = args.tag or f"{args.servo}-kd{args.servo_kd}-off{args.servo_offset}"
    sim = subprocess.Popen(
        [sys.executable, "-m", "g1_wbc.deploy.sim", "--headless", "--net", "lo"],
        cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(3.0)
    if sim.poll() is not None:
        print(sim.communicate()[0], file=sys.stderr)
        return 1

    overrides = {"command_timeout": args.command_timeout,
                 "state_timeout": max(args.command_timeout, 0.1),
                 "servo_kd_scale": args.servo_kd_scale}
    if args.servo_kd is not None:
        overrides["servo_kd"] = args.servo_kd
    if args.servo_offset is not None:
        overrides["servo_offset"] = args.servo_offset
    settings = DeploySettings(servo=args.servo, **overrides)
    source = Sources("recording", str(ROOT / "data" / "json" / "pico_stand.json"))

    schedule = [(3.0, "prepare"), (8.0, "start"),
                (10.0 + args.duration, "quit")]
    deploy_run.keyboard = ScriptedKeys(schedule)
    start = time.perf_counter()
    try:
        code = deploy_run.run(DdsProfile("sim", "lo", 0), settings, source,
                              args.log_dir / tag, 1, sim_knee_guard=True)
    finally:
        elapsed = time.perf_counter() - start
        sim.terminate()
        try:
            out = sim.communicate(timeout=3)[0]
        except subprocess.TimeoutExpired:
            sim.kill()
            out = ""
    print(f"[ab] tag={tag} exit={code} wall={elapsed:.1f}s")
    if "DDS sim" in out:
        print("[ab] sim:", " / ".join(out.strip().splitlines()[-3:]))
    summarize(args.log_dir / tag)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
