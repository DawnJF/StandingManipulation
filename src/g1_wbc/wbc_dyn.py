"""动力学级浮动基座全身控制（WBC）。

与 `wbc.py` 的速度级运动学 IK 不同，这里直接求解加速度与力矩：

    x = [q̈(35), f_c(12), τ(29), s(12)]

约束：

- 浮动基座动力学等式：M q̈ + h = Sᵀ τ + J_cᵀ f_c
- 双脚不滑动（加速度级）：J_c q̈ + J̇_c q̇ = 0，带松弛 s
- 摩擦锥、法向力单边、CoP 在脚掌支撑多边形内、偏航力矩上限
- 关节力矩、关节/基座加速度限幅

任务（加权最小二乘）：

- 双手 6-DOF 加速度（位置/姿态 PD + 参考速度/加速度前馈）
- CoM 水平加速度（倒立摆 PD，把 CoM 拉回支撑中心）
- 骨盆高度、躯干直立
- 腿/腰姿态先验、关节阻尼

力矩通过位置执行器反解下发：
    τ = kp (ctrl - q) - kv q̇  ⇒  ctrl = q + (τ + kv q̇) / kp
"""

from __future__ import annotations

import time

import mujoco
import numpy as np
import scipy.sparse as spa
from clarabel import DefaultSettings, DefaultSolver, NonnegativeConeT, SolverStatus, ZeroConeT
from qpsolvers import solve_qp

from . import config
from .utils import mat_to_quat, quat_error


def _clip(vec, limit):
    vec = np.asarray(vec, dtype=float)
    norm = float(np.linalg.norm(vec))
    return vec * (limit / norm) if norm > limit else vec


class WholeBodyWBC:
    """接触力 + 全身逆动力学的浮动基座 WBC。"""

    def __init__(self, robot, data=None):
        self.r = robot
        self.m = robot.model
        self.d = robot.data if data is None else data
        self.cols = np.asarray(robot.ik_dof_cols, dtype=int)
        self.n = len(self.cols)
        self.nj = robot.n_joints
        self.nv = self.m.nv
        self.dt = config.SIM_TIMESTEP

        self.total_mass = float(self.m.body_subtreemass[0])
        self.gravity = abs(float(self.m.opt.gravity[2]))

        self.site_body = {
            key: int(self.m.site_bodyid[sid]) for key, sid in robot.site_ids.items()
        }
        self.foot_keys = ("left_foot", "right_foot")
        self.foot_bodies = {
            "left_foot": robot.body_ids["left_ankle"],
            "right_foot": robot.body_ids["right_ankle"],
        }
        self.foot_geoms = self._split_foot_geoms()
        # 逐接触球建模：每个脚 4 个球，共 8 个 3D 点力
        self.contact_gids = [gid for key in self.foot_keys
                             for gid in self.foot_geoms[key]]
        self.contact_foot = {}
        self.contact_body = {}
        for key in self.foot_keys:
            for gid in self.foot_geoms[key]:
                self.contact_foot[gid] = key
                self.contact_body[gid] = int(self.m.geom_bodyid[gid])
        self.n_contacts = len(self.contact_gids)
        self.head_body = robot.body_ids["torso"]
        self.head_geom = robot.head_geom

        # 执行器参数
        self.act_ids = np.asarray(robot.body_act_ids, dtype=int)
        self.kp = self.m.actuator_gainprm[self.act_ids, 0].copy()
        self.kv = -self.m.actuator_biasprm[self.act_ids, 2].copy()
        self.tau_lim = np.abs(self.m.actuator_forcerange[self.act_ids, 0]).copy()
        self.tau_lim = np.where(self.tau_lim > 1e-6,
                                self.tau_lim * config.WBC_TAU_LIMIT_SCALE,
                                config.WBC_TAU_FALLBACK)
        self.qpos_adr = np.asarray(robot.body_qpos_adr, dtype=int)
        self.dof_adr = np.asarray(robot.body_dof_adr, dtype=int)
        self.n_nonarm = robot.n_nonarm

        # q̈ 限幅
        qdd = np.full(self.nj, config.WBC_QDD_ARM_MAX)
        qdd[:self.n_nonarm] = config.WBC_QDD_LEG_MAX
        self.qdd_joint_max = qdd

        # 缓存
        self.M = np.zeros((self.nv, self.nv))
        self.Jcom = np.zeros((3, self.nv))
        self.jacp = np.zeros((3, self.nv))
        self.jacr = np.zeros((3, self.nv))
        self.jacp_dot = np.zeros((3, self.nv))
        self.jacr_dot = np.zeros((3, self.nv))

        # QP 变量布局：x = [q̈(n), f_c(3·8), τ(29), s(3·8)]
        self.nf = 3 * self.n_contacts
        self.n_slack = 3 * self.n_contacts
        self.i_f = self.n
        self.i_tau = self.i_f + self.nf
        self.i_s = self.i_tau + self.nj
        self.nx = self.i_s + self.n_slack
        self._Jc = np.zeros((self.nf, self.n))
        self._Jdc_qvel = np.zeros(self.nf)
        self._jp = np.zeros((3, self.nv))
        self._jp_dot = np.zeros((3, self.nv))
        # 恒定任务矩阵，避免每步分配
        self._S = np.zeros((self.n, self.nj))
        self._S[6:, :] = np.eye(self.nj)
        self._A_posture = np.zeros((self.nj, self.n))
        self._A_posture[:, 6:] = np.eye(self.nj)
        self._A_xy = np.zeros((2, self.n))
        self._A_xy[0, 0] = 1.0
        self._A_xy[1, 1] = 1.0
        self._A_base_rot = np.zeros((3, self.n))
        self._A_base_rot[:, 3:6] = np.eye(3)
        self._A_base_z = np.zeros((1, self.n))
        self._A_base_z[0, 2] = 1.0
        self._alloc_qp()

        self.com_z0 = float(robot.data.subtree_com[0][2])
        self.base_z0 = float(robot.data.qpos[2])

        self.solve_time = 0.0
        self.last_status = "uninitialized"
        self.last_info: dict = {}

    # ------------------------------------------------------------------ #
    def _alloc_qp(self):
        """预分配 QP 的定长矩阵：约束结构不随时间变化，每步只刷新数值。"""
        n, nx = self.n, self.nx
        # P 的结构固定为「前 n 阶任务块（稠密）+ 其余对角」
        rows = np.concatenate([np.repeat(np.arange(n), n), np.arange(n, nx)])
        cols = np.concatenate([np.tile(np.arange(n), n), np.arange(n, nx)])
        self._P = spa.csc_matrix((np.zeros(n * n + nx - n), (rows, cols)),
                                 shape=(nx, nx))
        self._P_task = np.zeros((n, n))
        self._P_diag = np.concatenate([
            np.full(self.nf, config.WBC_W_FORCE_REG),
            np.full(self.nj, config.WBC_W_TAU_REG),
            np.full(self.n_slack, config.WBC_W_SLACK),
        ])
        self._qv = np.zeros(nx)

        # 等式：动力学 n 行 + 每个接触点 3 行不滑动；S/slack 单位块恒定
        self._A_eq = np.zeros((n + self.n_slack, nx))
        self._b_eq = np.zeros(n + self.n_slack)
        self._A_eq[:n, self.i_tau:self.i_tau + self.nj] = -self._S
        self._A_eq[n:, self.i_s:] = np.eye(self.n_slack)

        # 不等式：每点 4 行摩擦锥 + 2 行总法向力 + 每脚每轴 2 行 CoP
        n_in = 4 * self.n_contacts + 2 + 8
        self._G = np.zeros((n_in, nx))
        self._h_ineq = np.zeros(n_in)
        mu = config.WBC_MU_FOOT
        r = 0
        for j in range(self.n_contacts):
            base = self.i_f + 3 * j
            for coef in ((1.0, 0.0, -mu), (-1.0, 0.0, -mu),
                         (0.0, 1.0, -mu), (0.0, -1.0, -mu)):
                self._G[r, base:base + 3] = coef
                r += 1
        self._fz_rows = (r, r + 1)
        fz_row = np.zeros(nx)
        for j in range(self.n_contacts):
            fz_row[self.i_f + 3 * j + 2] = 1.0
        self._G[r] = fz_row
        self._G[r + 1] = -fz_row
        r += 2
        self._cop_rows = []
        for key in self.foot_keys:
            idx = [j for j, gid in enumerate(self.contact_gids)
                   if self.contact_foot[gid] == key]
            if not idx:
                continue
            geoms = [self.contact_gids[j] for j in idx]
            fz_cols = np.array([self.i_f + 3 * j + 2 for j in idx])
            for axis in (0, 1):
                self._cop_rows.append((r, axis, geoms, fz_cols))
                r += 2

        # 盒约束（常量）
        lb = np.full(nx, -np.inf)
        ub = np.full(nx, np.inf)
        lb[0:3] = -config.WBC_QDD_BASE_LIN_MAX
        ub[0:3] = config.WBC_QDD_BASE_LIN_MAX
        lb[3:6] = -config.WBC_QDD_BASE_ANG_MAX
        ub[3:6] = config.WBC_QDD_BASE_ANG_MAX
        lb[6:n] = -self.qdd_joint_max
        ub[6:n] = self.qdd_joint_max
        for j in range(self.n_contacts):
            base = self.i_f + 3 * j
            lb[base:base + 2] = -config.WBC_FXY_MAX
            ub[base:base + 2] = config.WBC_FXY_MAX
            lb[base + 2] = config.WBC_FZ_POINT_MIN
            ub[base + 2] = config.WBC_FZ_POINT_MAX
        lb[self.i_tau:self.i_tau + self.nj] = -self.tau_lim
        ub[self.i_tau:self.i_tau + self.nj] = self.tau_lim
        lb[self.i_s:] = -config.WBC_SLACK_MAX
        ub[self.i_s:] = config.WBC_SLACK_MAX
        self._lb, self._ub = lb, ub

        self._identity = spa.identity(nx, format="csc")
        self._box = spa.vstack([-self._identity, self._identity],
                               format="csc")
        self._cones = [ZeroConeT(n + self.n_slack),
                       NonnegativeConeT(self._G.shape[0] + 2 * nx)]
        self._settings = DefaultSettings()
        self._settings.verbose = False

    def _solve_qp(self):
        """直接调用 Clarabel（与 qpsolvers 的 clarabel 后端同一求解器）。"""
        n = self.n
        self._P.data[:n * n] = self._P_task.ravel(order="F")
        self._P.data[n * n:] = self._P_diag
        A = spa.vstack([spa.csc_matrix(self._A_eq),
                        spa.csc_matrix(self._G),
                        self._box], format="csc")
        b = np.concatenate([self._b_eq, self._h_ineq,
                            -self._lb, self._ub])
        res = DefaultSolver(self._P, self._qv, A, b, self._cones,
                            self._settings).solve()
        if res.status != SolverStatus.Solved:
            return None
        return np.asarray(res.x, dtype=float)

    # ------------------------------------------------------------------ #
    def _split_foot_geoms(self):
        out = {"left_foot": [], "right_foot": []}
        for gid in self.r.foot_contact_geoms:
            body = int(self.m.geom_bodyid[gid])
            if body == self.foot_bodies["left_foot"]:
                out["left_foot"].append(int(gid))
            elif body == self.foot_bodies["right_foot"]:
                out["right_foot"].append(int(gid))
        return out

    def _site6(self, key):
        sid = self.r.site_ids[key]
        body = self.site_body[key]
        point = self.d.site_xpos[sid]
        mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, sid)
        mujoco.mj_jacDot(self.m, self.d, self.jacp_dot, self.jacr_dot,
                         point, body)
        return (self.jacp[:, self.cols].copy(),
                self.jacr[:, self.cols].copy(),
                self.jacp_dot[:, self.cols].copy(),
                self.jacr_dot[:, self.cols].copy())

    def _body_rot_jac(self, body_key):
        bid = self.r.body_ids[body_key]
        mujoco.mj_jacBody(self.m, self.d, None, self.jacr, bid)
        mujoco.mj_jacDot(self.m, self.d, None, self.jacr_dot,
                         self.d.xipos[bid], bid)
        return self.jacr[:, self.cols].copy(), self.jacr_dot[:, self.cols].copy()

    def _com_jac(self):
        mujoco.mj_jacSubtreeCom(self.m, self.d, self.Jcom, 0)
        return self.Jcom[:, self.cols].copy()

    # ------------------------------------------------------------------ #
    def _contact_state(self):
        """返回每个接触球是否着地，以及每只脚的接触点数。"""
        active = set()
        for c in self.d.contact:
            for g in (int(c.geom1), int(c.geom2)):
                if g in self.contact_foot:
                    active.add(g)
        per_foot = {k: 0 for k in self.foot_keys}
        for gid in active:
            per_foot[self.contact_foot[gid]] += 1
        return dict(active=active, per_foot=per_foot,
                    any=bool(active))

    # ------------------------------------------------------------------ #
    def solve(self, hands, com_ref, base_z_ref, posture, torso_ref=None,
              head_ref=None, head_gate=1.0, base_quat_ref=None,
              base_xy_ref=None, hand_weight_scale=1.0):
        """求解一步 WBC。

        hands: {key: dict(pos, vel, acc, quat, omega, alpha)}
        com_ref: (2,) CoM 水平参考
        base_z_ref: 骨盆高度参考
        posture: 29 维姿态先验
        head_ref: (2,) 头部水平参考（前后/侧向），None 表示不约束
        head_gate: 0–1，头部任务权重缩放（大幅躯干前倾时降低）
        base_quat_ref: (4,) 基座姿态参考，None 表示不约束
        base_xy_ref: (2,) 骨盆水平位置参考，None 表示不约束
        hand_weight_scale: 手部任务权重缩放；治理器冻结目标时降低优先级，
            让平衡/足端任务接管（目标位置本身不变）
        """
        d = self.d
        m = self.m
        qvel = d.qvel
        qvel_c = qvel[self.cols]
        cols = self.cols
        n = self.n
        nf = self.nf
        i_f, i_tau, i_s, nx = self.i_f, self.i_tau, self.i_s, self.nx

        # ---- 质量矩阵 / 偏置力 ----
        mujoco.mj_fullM(m, self.M, d.qM)
        Mb = self.M[np.ix_(cols, cols)]

        # ---- 逐接触点：支撑脚全部 8 个接触点始终保留力变量（不按瞬时 ncon
        # 清零，否则脚跟离地后 CoP 永远回不去） ----
        contact = self._contact_state()
        Jc = self._Jc
        Jdc_qvel = self._Jdc_qvel
        jp, jp_dot = self._jp, self._jp_dot
        for j, gid in enumerate(self.contact_gids):
            point = d.geom_xpos[gid]
            mujoco.mj_jac(m, d, jp, None, point, self.contact_body[gid])
            mujoco.mj_jacDot(m, d, jp_dot, None, point, self.contact_body[gid])
            Jc[3 * j:3 * j + 3] = jp[:, cols]
            Jdc_qvel[3 * j:3 * j + 3] = jp_dot[:, cols] @ qvel_c

        # ---- 任务堆叠：只更新前 n 阶块（其余列恒为零） ----
        P = self._P_task
        P[:] = 0.0
        qv = self._qv
        qv[:] = 0.0

        def add_task(A, b, w):
            b = np.asarray(b, dtype=float)
            P[:] += w * (A.T @ A)
            qv[:n] -= w * (A.T @ b)

        # 双手
        w_hand_pos = config.WBC_W_HAND_POS * hand_weight_scale
        w_hand_rot = config.WBC_W_HAND_ROT * hand_weight_scale
        for key in ("left_hand", "right_hand"):
            sid = self.r.site_ids[key]
            Jp, Jr, Jdp, Jdr = self._site6(key)
            ref = hands[key]
            p_now = d.site_xpos[sid]
            v_now = Jp @ qvel_c
            ep = _clip(np.asarray(ref["pos"]) - p_now, config.WBC_CLIP_HAND_POS)
            ev = np.asarray(ref["vel"]) - v_now
            a_des = (np.asarray(ref["acc"]) + config.WBC_KP_HAND_POS * ep
                     + config.WBC_KD_HAND_POS * ev)
            a_des = _clip(a_des, config.WBC_A_HAND_POS_MAX)
            jdp_term = Jdp @ qvel_c if config.WBC_USE_HAND_JDDOT else np.zeros(3)
            add_task(Jp, a_des - jdp_term, w_hand_pos)

            q_now = mat_to_quat(d.site_xmat[sid].reshape(3, 3))
            w_now = Jr @ qvel_c
            er = _clip(quat_error(ref["quat"], q_now), config.WBC_CLIP_HAND_ROT)
            alpha = (np.asarray(ref["alpha"])
                     + config.WBC_KP_HAND_ROT * er
                     + config.WBC_KD_HAND_ROT * (np.asarray(ref["omega"]) - w_now))
            alpha = _clip(alpha, config.WBC_A_HAND_ROT_MAX)
            jdr_term = Jdr @ qvel_c if config.WBC_USE_HAND_JDDOT else np.zeros(3)
            add_task(Jr, alpha - jdr_term, w_hand_rot)
        # CoM 水平（倒立摆 PD）。Jdot·q̇ 用差分估计在 500 Hz 下噪声很大，
        # 会破坏闭环稳定性；这里只保留位置/速度反馈，实际接触力由 QP 分配。
        Jcom = self._com_jac()
        com_now = d.subtree_com[0]
        vcom = Jcom @ qvel_c
        a_com = (config.WBC_OMEGA_LIP ** 2 * (np.asarray(com_ref) - com_now[:2])
                 - 2.0 * config.WBC_ZETA_LIP * config.WBC_OMEGA_LIP * vcom[:2])
        a_com = _clip(a_com, config.WBC_A_COM_MAX)
        add_task(Jcom[:2], a_com, config.WBC_W_COM)

        # CoM 垂直：跟随参考高度，抑制“用竖直力把身体顶起来”的跳起
        com_z_ref = self.com_z0 + (float(base_z_ref) - self.base_z0)
        a_com_z = (config.WBC_KP_COM_Z * (com_z_ref - com_now[2])
                   - config.WBC_KD_COM_Z * vcom[2])
        a_com_z = float(np.clip(a_com_z, -config.WBC_A_COM_Z_MAX,
                                config.WBC_A_COM_Z_MAX))
        add_task(Jcom[2:3], np.array([a_com_z]), config.WBC_W_COM_Z)

        # 骨盆高度
        a_z = (config.WBC_KP_BASE_Z * (float(base_z_ref) - d.qpos[2])
               - config.WBC_KD_BASE_Z * d.qvel[2])
        add_task(self._A_base_z, np.array([a_z]), config.WBC_W_BASE_Z)

        # 骨盆水平位置：抑制“用屈膝把骨盆整体平移出去”的伪策略
        if base_xy_ref is not None:
            a_xy = (config.WBC_KP_BASE_XY * (np.asarray(base_xy_ref) - d.qpos[:2])
                    - config.WBC_KD_BASE_XY * d.qvel[:2])
            a_xy = _clip(a_xy, config.WBC_A_BASE_XY_MAX)
            add_task(self._A_xy, a_xy, config.WBC_W_BASE_XY)

        # 脚掌保持水平（允许绕踝关节转动，不再用硬角加速度约束锁死脚姿态）
        for key in self.foot_keys:
            if contact["per_foot"][key] == 0:
                continue
            sid = self.r.site_ids[key]
            Jp_f, Jr_f, Jdp_f, Jdr_f = self._site6(key)
            # 脚 site 位置反馈，抑制扭矩控制下 8–9 mm 的缓慢滑移
            p_now = d.site_xpos[sid]
            v_now = Jp_f @ qvel_c
            p_ref = self.r.foot_anchor[key][0]
            a_p = (config.WBC_KP_FOOT_POS * (p_ref - p_now)
                   - config.WBC_KD_FOOT_POS * v_now)
            a_p = _clip(a_p, config.WBC_A_FOOT_POS_MAX)
            add_task(Jp_f, a_p - Jdp_f @ qvel_c, config.WBC_W_FOOT_POS)

            q_now = mat_to_quat(d.site_xmat[sid].reshape(3, 3))
            w_now = Jr_f @ qvel_c
            ref_q = self.r.foot_anchor[key][1]
            alpha_f = (config.WBC_KP_FOOT_ORIENT * quat_error(ref_q, q_now)
                       - config.WBC_KD_FOOT_ORIENT * w_now)
            alpha_f = _clip(alpha_f, config.WBC_A_FOOT_ORIENT_MAX)
            add_task(Jr_f, alpha_f - Jdr_f @ qvel_c,
                     config.WBC_W_FOOT_ORIENT)

        # 躯干直立
        Jr_t, Jdr_t = self._body_rot_jac("torso")
        torso_now = d.xquat[self.r.body_ids["torso"]]
        ref_t = self.r.torso_quat if torso_ref is None else torso_ref
        w_t = Jr_t @ qvel_c
        alpha_t = (config.WBC_KP_TORSO * quat_error(ref_t, torso_now)
                   - config.WBC_KD_TORSO * w_t)
        a_t = _clip(alpha_t, config.WBC_A_TORSO_MAX)
        add_task(Jr_t, a_t - Jdr_t @ qvel_c, config.WBC_W_TORSO)

        # 头部水平稳定：G1 没有颈关节，头是 torso 上的固定点。任务直接约束
        # 头部点前后/侧向加速度，让 WBC 优先用踝/髋平移而不是躯干俯仰来平衡，
        # 这正是“手操作时头部不要前后晃”的物理落点。
        if head_ref is not None and head_gate > 0.0:
            p_head = d.geom_xpos[self.head_geom]
            jp_h = np.zeros((3, self.nv))
            jp_h_dot = np.zeros((3, self.nv))
            mujoco.mj_jac(m, d, jp_h, None, p_head, self.head_body)
            mujoco.mj_jacDot(m, d, jp_h_dot, None, p_head, self.head_body)
            Jh = jp_h[:, cols]
            Jhd = jp_h_dot[:, cols] @ qvel_c
            v_head = Jh @ qvel_c
            a_head = (config.WBC_KP_HEAD_POS * (np.asarray(head_ref) - p_head[:2])
                      - config.WBC_KD_HEAD_POS * v_head[:2])
            a_head = _clip(a_head, config.WBC_A_HEAD_MAX)
            add_task(Jh[0:1], np.array([a_head[0] - Jhd[0]]),
                     config.WBC_W_HEAD_POS * head_gate)
            add_task(Jh[1:2], np.array([a_head[1] - Jhd[1]]),
                     config.WBC_W_HEAD_POS * config.WBC_HEAD_Y_SCALE * head_gate)

        # 基座姿态：浮基自由度本身很轻（相对腿/腰），加一个显式直立任务
        # 可以防止手臂反作用先推动基座、再经躯干任务间接拉回。
        if base_quat_ref is not None:
            w_b = qvel_c[3:6]
            alpha_b = (config.WBC_KP_BASE_ORIENT
                       * quat_error(np.asarray(base_quat_ref), d.qpos[3:7])
                       - config.WBC_KD_BASE_ORIENT * w_b)
            alpha_b = _clip(alpha_b, config.WBC_A_BASE_ORIENT_MAX)
            add_task(self._A_base_rot, alpha_b, config.WBC_W_BASE_ORIENT)

        # 姿态先验 + 关节阻尼
        qj = d.qpos[self.qpos_adr]
        qdj = d.qvel[self.dof_adr]
        A_j = self._A_posture
        qdd_post = (config.WBC_KP_POSTURE * (posture - qj)
                    - config.WBC_KD_POSTURE * qdj)
        add_task(A_j[:self.n_nonarm], qdd_post[:self.n_nonarm],
                 config.WBC_W_POSTURE)
        qdd_arm = (config.WBC_KP_POSTURE_ARM * (posture[self.n_nonarm:] - qj[self.n_nonarm:])
                   - config.WBC_KD_POSTURE_ARM * qdj[self.n_nonarm:])
        add_task(A_j[self.n_nonarm:], qdd_arm, config.WBC_W_POSTURE_ARM)
        add_task(A_j, -config.WBC_KD_JOINT_DAMP * qdj, config.WBC_W_DAMP)

        # ---- 正则项 ----
        P.flat[::n + 1] += config.WBC_W_QDD_REG
        force_nom = self.total_mass * self.gravity / self.n_contacts
        qv[i_f + 2:i_f + nf:3] -= config.WBC_W_FORCE_REG * force_nom

        # ---- 等式：动力学 + 接触不滑动（S 与 slack 单位块已预置） ----
        A_eq = self._A_eq
        A_eq[:n, :n] = Mb
        A_eq[:n, i_f:i_f + nf] = -Jc.T
        self._b_eq[:n] = -d.qfrc_bias[cols]
        A_eq[n:, :n] = Jc
        self._b_eq[n:] = -Jdc_qvel

        # ---- 不等式：摩擦锥/总法向力行恒定，只刷新 CoP 行 ----
        G = self._G
        mg = self.total_mass * self.gravity
        r_max, r_min = self._fz_rows
        if contact["any"]:
            self._h_ineq[r_max] = config.WBC_FZ_TOTAL_MAX_SCALE * mg
            self._h_ineq[r_min] = -config.WBC_FZ_TOTAL_MIN_SCALE * mg
        else:
            # 双脚离地时这两行失效（每点 fz ≤ 300 N，1e9 等效无约束）
            self._h_ineq[r_max] = 1.0e9
            self._h_ineq[r_min] = 1.0e9
        shrink = config.WBC_COP_SHRINK
        for r_hi, axis, geoms, fz_cols in self._cop_rows:
            xyz = np.array([d.geom_xpos[g][axis] for g in geoms])
            G[r_hi, fz_cols] = xyz - (xyz.max() - shrink)
            G[r_hi + 1, fz_cols] = (xyz.min() + shrink) - xyz

        # ---- 求解 ----
        t0 = time.perf_counter()
        x = self._solve_qp()
        self.solve_time = time.perf_counter() - t0

        if x is None:
            # 兜底：OSQP 对偶问题更鲁棒，仍失败则交给上层回退
            x = solve_qp(self._P, qv, G=self._G, h=self._h_ineq,
                         A=A_eq, b=self._b_eq, lb=self._lb, ub=self._ub,
                         solver="osqp")
            self.solve_time = time.perf_counter() - t0

        if x is None:
            self.last_status = "failed"
            self.last_info = dict(contact=contact)
            return None

        self.last_status = "solved"
        self.last_info = dict(
            contact=contact,
            qdd=x[:n],
            force=x[i_f:i_f + nf],
            tau=x[i_tau:i_tau + self.nj],
            slack=x[i_s:i_s + self.n_slack],
            com=np.asarray(com_ref, float).copy(),
            a_com=np.asarray(a_com, float).copy(),
            Jcom=Jcom.copy(),
            vcom=vcom.copy(),
            solve_time=self.solve_time,
        )
        return x[i_tau:i_tau + self.nj].copy()

    # ------------------------------------------------------------------ #
    def apply(self, tau):
        """把关节力矩反解为位置执行器指令。"""
        if tau is None:
            return
        d = self.d
        q = d.qpos[self.qpos_adr]
        qd = d.qvel[self.dof_adr]
        # 关节力矩阻尼：抑制接触/位置执行器之间的高频极限环
        tau = np.asarray(tau, float) - config.WBC_TAU_DAMP * qd
        ctrl = q + (tau + self.kv * qd) / np.maximum(self.kp, 1e-6)
        ctrl = np.clip(ctrl, self.r.body_joint_lo, self.r.body_joint_hi)
        d.ctrl[self.act_ids] = ctrl
        d.ctrl[self.r.finger_act_ids] = self.r.finger_ctrl
