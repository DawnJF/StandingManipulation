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

from .. import config
from ..utils import mat_to_quat, quat_error


def _clip(vec, limit):
    v = np.asarray(vec, dtype=float)
    n2 = float(v @ v)
    if n2 > limit * limit:
        return v * (limit / np.sqrt(n2))
    return v


class WholeBodyWBC:
    """接触力 + 全身逆动力学的浮动基座 WBC。

    控制器不再直接读仿真 `MjData`：每拍通过 `update_state(qpos, qvel)`
    注入当前状态（仿真=真值，真机=估计值），内部用自己的 `MjData` 做
    运动学/动力学。这样同一份 WBC 可以在仿真和真机上完全一致地运行。
    """

    def __init__(self, robot, *, knee_guard=False):
        self.r = robot
        self.m = robot.model
        # 控制器私有数据：只用于由 qpos/qvel 计算 M、h、雅可比，不参与仿真步进
        self.d = mujoco.MjData(self.m)
        # 只用标称站姿常量初始化，第一拍就会被 update_state(估计状态) 覆盖
        self.d.qpos[:] = robot.home_qpos
        self.d.qvel[:] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.cols = np.asarray(robot.ik_dof_cols, dtype=int)
        self.n = len(self.cols)
        self.nj = robot.n_joints
        self.nv = self.m.nv
        self.dt = config.SIM_TIMESTEP
        self._foot_contact = np.ones(2)
        # 足端任务基准：启动时的脚 site 位姿。调用方每拍从估计状态注入，
        # 不能读 `robot.foot_anchor`（那是仿真标称值）。
        self.foot_anchor = {key: (pos.copy(), quat.copy())
                            for key, (pos, quat) in robot.foot_anchor.items()}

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
        self._guarded_knees = np.array([
            i for i, name in enumerate(robot.body_joint_names)
            if name in ("left_knee_pitch_joint", "right_knee_pitch_joint")
        ], dtype=int) if knee_guard else np.empty(0, dtype=int)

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

        self.com_z0 = float(self.d.subtree_com[0][2])
        self.base_z0 = float(robot.home_base[2])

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

        self._settings = DefaultSettings()
        self._settings.verbose = False
        self._settings.tol_gap_abs = config.WBC_QP_TOL
        self._settings.tol_gap_rel = config.WBC_QP_TOL
        self._settings.tol_feas = config.WBC_QP_TOL
        self._alloc_assembled()

    def _alloc_assembled(self):
        """预分配 [A_eq; G; -I; I] 与 b 的稀疏结构，每步只刷新数值。

        旧实现每步 `spa.vstack` 重新分配整块 A（约 0.5 ms/拍），是纯 Python
        额外开销；约束稀疏结构固定，可以完全复用。
        """
        n, nf, ns, nx = self.n, self.nf, self.n_slack, self.nx
        i_f, i_tau, i_s = self.i_f, self.i_tau, self.i_s
        g_off = n + ns
        blocks = []
        blocks.append((np.repeat(np.arange(n), n), np.tile(np.arange(n), n)))
        blocks.append((np.repeat(np.arange(n), nf),
                       np.tile(np.arange(i_f, i_f + nf), n)))
        blocks.append((np.arange(6, n), i_tau + np.arange(n - 6)))
        blocks.append((np.arange(n, n + ns), np.arange(i_s, i_s + ns)))
        # 接触等式行还包含 Jc（每步在 solve 里写入 _A_eq[n:, :n]）
        blocks.append((np.repeat(np.arange(n, n + ns), n),
                       np.tile(np.arange(n), ns)))
        fric_r, fric_c = [], []
        for j in range(self.n_contacts):
            base = i_f + 3 * j
            for k in range(4):
                fric_r += [g_off + 4 * j + k] * 3
                fric_c += [base, base + 1, base + 2]
        blocks.append((np.array(fric_r), np.array(fric_c)))
        fz_cols = np.arange(i_f + 2, i_f + nf, 3)
        blocks.append((np.concatenate([
            np.full(self.n_contacts, g_off + self._fz_rows[0]),
            np.full(self.n_contacts, g_off + self._fz_rows[1])]),
            np.concatenate([fz_cols] * 2)))
        cop_r, cop_c = [], []
        for r_hi, axis, geoms, cols in self._cop_rows:
            for rr in (g_off + r_hi, g_off + r_hi + 1):
                cop_r += [rr] * len(cols)
                cop_c += list(cols)
        self._cop_g_rows = np.asarray(cop_r, int) - g_off
        self._cop_g_cols = np.asarray(cop_c, int)
        blocks.append((np.array(cop_r), np.array(cop_c)))
        box_off = g_off + self._G.shape[0]
        box_r = np.arange(box_off, box_off + 2 * nx)
        box_c = np.concatenate([np.arange(nx), np.arange(nx)])
        blocks.append((box_r, box_c))

        rows = np.concatenate([b[0] for b in blocks])
        cols = np.concatenate([b[1] for b in blocks])
        n_rows = box_off + 2 * nx
        A = spa.csc_matrix((np.zeros(len(rows)), (rows, cols)),
                           shape=(n_rows, nx))
        col_of = np.repeat(np.arange(nx), np.diff(A.indptr))
        pos = {(int(r), int(c)): i
               for i, (r, c) in enumerate(zip(A.indices, col_of))}
        self._A = A
        self._A_idx = [np.array([pos[(int(r), int(c))]
                                 for r, c in zip(rr, cc)], dtype=int)
                       for rr, cc in blocks]
        self._b = np.zeros(n_rows)
        self._box_off = box_off
        self._cones = [ZeroConeT(n + ns),
                       NonnegativeConeT(self._G.shape[0] + 2 * nx)]
        self._one_tau = np.full(n - 6, -1.0)
        self._one_slack = np.ones(ns)
        self._box_vals = np.concatenate([-np.ones(nx), np.ones(nx)])
        fr = np.arange(4 * self.n_contacts)
        self._fric_g_rows = np.repeat(fr, 3)
        self._fric_g_cols = np.repeat(i_f + 3 * (fr // 4), 3) \
            + np.tile(np.arange(3), len(fr))

    def set_foot_anchor(self, anchor):
        if anchor:
            self.foot_anchor = {key: (np.asarray(val[0], float).copy(),
                                      np.asarray(val[1], float).copy())
                                for key, val in anchor.items()}

    def update_state(self, qpos, qvel, foot_contact=None, foot_anchor=None):
        """注入当前机器人状态（仿真与真机都只能是估计值）。

        必须用完整的 `mj_forward`：只调 `mj_crb` 不会填充 `qM`（实测质量
        矩阵为零），会把动力学约束变成退化问题。
        """
        self.d.qpos[:] = qpos
        self.d.qvel[:] = qvel
        mujoco.mj_forward(self.m, self.d)
        if foot_contact is not None:
            self._foot_contact = np.asarray(foot_contact, float)
        if foot_anchor:
            self.set_foot_anchor(foot_anchor)

    def _solve_qp(self):
        """直接调用 Clarabel（预分配 A/b，只刷新数值）。"""
        n, ns = self.n, self.n_slack
        self._P.data[:n * n] = self._P_task.ravel(order="F")
        self._P.data[n * n:] = self._P_diag
        for idx, vals in zip(self._A_idx, self._assemble_blocks()):
            self._A.data[idx] = vals
        self._b[:n + ns] = self._b_eq
        self._b[n + ns:self._box_off] = self._h_ineq
        self._b[self._box_off:self._box_off + self.nx] = -self._lb
        self._b[self._box_off + self.nx:] = self._ub
        res = DefaultSolver(self._P, self._qv, self._A, self._b,
                            self._cones, self._settings).solve()
        if res.status != SolverStatus.Solved:
            return None
        return np.asarray(res.x, dtype=float)

    def _assemble_blocks(self):
        """按 `_A_idx` 的顺序返回各块数值（全矢量，无 Python 循环）。"""
        n, nf, ns = self.n, self.nf, self.n_slack
        G = self._G
        r_max, r_min = self._fz_rows
        fz_cols = np.arange(self.i_f + 2, self.i_f + nf, 3)
        return [
            self._A_eq[:n, :n].ravel(),
            self._A_eq[:n, self.i_f:self.i_f + nf].ravel(),
            self._one_tau,
            self._one_slack,
            self._A_eq[n:, :n].ravel(),
            G[self._fric_g_rows, self._fric_g_cols],
            np.concatenate([G[r_max, fz_cols], G[r_min, fz_cols]]),
            G[self._cop_g_rows, self._cop_g_cols],
            self._box_vals,
        ]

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
        """由注入的接触状态给出每只脚的接触点数（仿真真值/真机估计）。"""
        per_foot = {key: int(self._foot_contact[i] > 0.5)
                    for i, key in enumerate(self.foot_keys)}
        return dict(active=set(), per_foot=per_foot,
                    any=bool(any(per_foot.values())))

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
            p_ref = self.foot_anchor[key][0]
            a_p = (config.WBC_KP_FOOT_POS * (p_ref - p_now)
                   - config.WBC_KD_FOOT_POS * v_now)
            a_p = _clip(a_p, config.WBC_A_FOOT_POS_MAX)
            add_task(Jp_f, a_p - Jdp_f @ qvel_c, config.WBC_W_FOOT_POS)

            q_now = mat_to_quat(d.site_xmat[sid].reshape(3, 3))
            w_now = Jr_f @ qvel_c
            ref_q = self.foot_anchor[key][1]
            alpha_f = (config.WBC_KP_FOOT_ORIENT * quat_error(ref_q, q_now)
                       - config.WBC_KD_FOOT_ORIENT * w_now)
            alpha_f = _clip(alpha_f, config.WBC_A_FOOT_ORIENT_MAX)
            add_task(Jr_f, alpha_f - Jdr_f @ qvel_c,
                     config.WBC_W_FOOT_ORIENT)

        # 躯干直立
        Jr_t, Jdr_t = self._body_rot_jac("torso")
        torso_now = d.xquat[self.r.body_ids["torso"]]
        # 无参考时保持当前（估计）姿态，不回退到仿真标称值
        ref_t = torso_now if torso_ref is None else torso_ref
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
        knee_guard = None
        x = None
        knees = self._guarded_knees
        if knees.size:
            # Predict q(T) under constant acceleration. The floor preserves some
            # knee flexion before the mechanical stop and its near-singular pose.
            horizon = config.DDS_SIM_KNEE_LOOKAHEAD_S
            floor = np.maximum(config.DDS_SIM_KNEE_MIN_RAD, self.r.body_joint_lo[knees])
            qdd_min = 2.0 * (floor - qj[knees] - horizon * qdj[knees]) / horizon**2
            cols_knee = 6 + knees
            original_lb = self._lb[cols_knee].copy()
            qdd_min = np.clip(qdd_min, original_lb, 0.9 * self._ub[cols_knee])
            if np.any(qdd_min > original_lb):
                try:
                    self._lb[cols_knee] = qdd_min
                    x = self._solve_qp()
                finally:
                    self._lb[cols_knee] = original_lb
                knee_guard = dict(qdd_min=qdd_min.tolist(), relaxed=x is None)
        if x is None:
            x = self._solve_qp()

        if x is None:
            # 兜底：OSQP 对偶问题更鲁棒，仍失败则交给上层回退
            x = solve_qp(self._P, qv, G=self._G, h=self._h_ineq,
                         A=A_eq, b=self._b_eq, lb=self._lb, ub=self._ub,
                         solver="osqp")
        self.solve_time = time.perf_counter() - t0

        if x is None:
            self.last_status = "failed"
            self.last_info = dict(contact=contact, knee_guard=knee_guard)
            return None

        if knee_guard is not None:
            knee_guard["qdd_solved"] = x[6 + knees].tolist()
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
            knee_guard=knee_guard,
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
