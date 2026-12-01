"""真机链路的组装：只替换 plant，参考/控制器/主循环复用核心实现。"""

from __future__ import annotations

from .. import config
from ..control.controller import WbcController
from ..pipeline import make_posture, make_reference
from ..runner import RealtimeRunner
from . import config as real
from .plant import G1Plant


def build_g1_runner(
    robot,
    stream,
    interface,
    bandwidth=config.CAUSAL_REF_OMEGA,
    control_every=1,
    log_every=2,
    control_hz=real.REAL_CONTROL_HZ,
    com_bias=0.0,
    plant: G1Plant | None = None,
):
    """真机链路：同一份参考/控制器，plant 换成 `G1Plant`。

    调用前需保证机器人处于 `control_hz` 对应的站立/准备姿态；姿态参考由
    真机第一帧估计状态构造，不复用仿真的骨盆高度。
    """
    if plant is None:
        plant = G1Plant(robot, interface, control_hz=control_hz)
    plant.reset()
    state = plant.state()
    posture = make_posture(
        robot, com_bias=com_bias, state=state, polygon=plant.support_polygon()
    )
    controller = WbcController(
        robot, state.qpos[robot.body_qpos_adr].copy(), control_every=control_every
    )
    runner = RealtimeRunner(
        stream,
        make_reference(bandwidth),
        posture,
        controller,
        plant,
        log_every=log_every,
    )
    return runner, plant
