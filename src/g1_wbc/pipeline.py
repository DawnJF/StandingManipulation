"""组装因果闭环：场景/PICO 流 + 参考 + WBC + 被控对象。

`build_runner` 用于仿真；真机链路在 `g1_wbc.deploy.pipeline`，两者只差
plant 和姿态初值来源，参考/控制器/主循环完全相同。核心模块不导入真机实现。
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import config
from .command.streams import StartupApproach
from .command.pico import PicoJsonStream, PicoRetarget
from .control.controller import WbcController
from .control.reference import CausalHandReference, HoldPosture
from .plant import MujocoPlant, Plant
from .runner import RealtimeRunner
from .utils import polygon_centroid, polygon_edges


def arm_mass_ratio(robot):
    m = robot.model
    arm = 0.0
    for name in ("left_shoulder_pitch_link", "right_shoulder_pitch_link"):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            arm += float(m.body_subtreemass[bid])
    return arm / max(float(m.body_subtreemass[0]), 1e-9)


def make_posture(robot, com_bias=0.0, state=None, polygon=None):
    """构造保持姿态参考。

    仿真与真机都传入估计器给出的第一帧状态与估计支撑多边形；`state=None`
    只保留给不跑控制的单元测试（用模型标称站姿）。
    """
    poly = robot.support_polygon() if polygon is None else polygon
    normals, offsets = polygon_edges(poly)
    if state is None:
        head_xy0 = robot.head_pos()[:2]
        base_z0 = float(robot.data.qpos[2])
        base_xy0 = robot.data.qpos[:2]
        base_quat0 = robot.data.qpos[3:7]
        torso_quat0 = robot.torso_quat
    else:
        head_xy0 = state.head_pos[:2]
        base_z0 = float(state.base_pos[2])
        base_xy0 = state.base_pos[:2]
        base_quat0 = state.base_quat
        torso_quat0 = state.torso_quat
    return HoldPosture(
        head_xy0=head_xy0,
        base_z0=base_z0,
        base_xy0=base_xy0,
        base_quat0=base_quat0,
        torso_quat0=torso_quat0,
        com0=(polygon_centroid(poly)
              + np.array([config.COM_BIAS_X + com_bias, 0.0])),
        normals=normals, offsets=offsets,
        arm_mass_ratio=arm_mass_ratio(robot),
        gravity=abs(float(robot.model.opt.gravity[2])),
    )


def make_reference(bandwidth):
    return CausalHandReference(
        omega=bandwidth, max_speed=None,
        max_acc=config.CAUSAL_REF_MAX_ACC, rot_tau=config.CAUSAL_ROT_TAU)


def build_runner(robot, stream, bandwidth=config.CAUSAL_REF_OMEGA,
                 control_every=1, log_every=1, drive_markers=False,
                 com_bias=0.0, sync_dt=None, plant: Plant | None = None):
    plant = MujocoPlant(robot) if plant is None else plant
    # 姿态参考与姿态先验全部用估计状态构造，不用仿真真值/标称 q_target
    plant.reset()
    state = plant.state()
    posture = make_posture(robot, com_bias=com_bias, state=state,
                           polygon=plant.support_polygon())
    controller = WbcController(
        robot, state.qpos[robot.body_qpos_adr].copy(),
        control_every=control_every)
    kwargs = {} if sync_dt is None else {"sync_dt": float(sync_dt)}
    return RealtimeRunner(stream, make_reference(bandwidth), posture,
                          controller, plant, log_every=log_every,
                          drive_markers=drive_markers, **kwargs)


def pico_pipeline(robot, approach_s=config.CAUSAL_APPROACH_S,
                  hold_s=config.CAUSAL_HOLD_S):
    inner = PicoJsonStream(config.PICO_JSON, PicoRetarget.from_robot(robot))
    # 起步锚点用标称站姿常量（= 估计器在首帧给出的手位），不是运行时真值
    hands = {key: (pos.copy(), quat.copy())
             for key, (pos, quat) in robot.hand_anchor.items()}
    stream = StartupApproach(
        inner,
        hands["left_hand"][0], hands["left_hand"][1],
        hands["right_hand"][0], hands["right_hand"][1],
        base_z=float(robot.home_base[2]), torso_pitch=0.0,
        approach_s=approach_s, hold_s=hold_s)
    return inner, stream
