"""组装因果闭环：场景/PICO 流 + 参考 + WBC + MuJoCo。"""

from __future__ import annotations

import mujoco
import numpy as np

from . import config
from .commands import StartupApproach
from .controllers import WbcController
from .pico_stream import PicoJsonStream, PicoRetarget
from .plants import MujocoPlant
from .reference import CausalHandReference, HoldPosture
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


def make_posture(robot, com_bias=0.0):
    poly = robot.support_polygon()
    normals, offsets = polygon_edges(poly)
    return HoldPosture(
        head_xy0=robot.head_pos()[:2],
        base_z0=float(robot.data.qpos[2]),
        base_xy0=robot.data.qpos[:2],
        base_quat0=robot.data.qpos[3:7],
        torso_quat0=robot.torso_quat,
        com0=(polygon_centroid(poly)
              + np.array([config.COM_BIAS_X + com_bias, 0.0])),
        normals=normals, offsets=offsets,
        arm_mass_ratio=arm_mass_ratio(robot),
        gravity=abs(float(robot.model.opt.gravity[2])),
    )


def build_runner(robot, stream, bandwidth=config.CAUSAL_REF_OMEGA,
                 control_every=1, log_every=1, drive_markers=False,
                 com_bias=0.0, sync_dt=None):
    plant = MujocoPlant(robot)
    reference = CausalHandReference(
        omega=bandwidth, max_speed=None,
        max_acc=config.CAUSAL_REF_MAX_ACC, rot_tau=config.CAUSAL_ROT_TAU)
    posture = make_posture(robot, com_bias=com_bias)
    controller = WbcController(robot, plant, robot.q_target,
                               control_every=control_every)
    kwargs = {} if sync_dt is None else {"sync_dt": float(sync_dt)}
    return RealtimeRunner(stream, reference, posture, controller, plant,
                          log_every=log_every, drive_markers=drive_markers,
                          **kwargs)


def pico_pipeline(robot, approach_s=config.CAUSAL_APPROACH_S,
                  hold_s=config.CAUSAL_HOLD_S):
    inner = PicoJsonStream(config.PICO_JSON, PicoRetarget.from_robot(robot))
    hands = {
        key: (robot.data.site_xpos[robot.site_ids[key]].copy(),
              robot.site_quat(key))
        for key in ("left_hand", "right_hand")
    }
    stream = StartupApproach(
        inner,
        hands["left_hand"][0], hands["left_hand"][1],
        hands["right_hand"][0], hands["right_hand"][1],
        base_z=float(robot.data.qpos[2]), torso_pitch=0.0,
        approach_s=approach_s, hold_s=hold_s)
    return inner, stream
