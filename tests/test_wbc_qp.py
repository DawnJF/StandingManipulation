"""QP 约束装配回归：预分配矩阵必须与稠密参考矩阵逐元素一致。

这条测试对应一次真实 bug：预分配时漏了接触等式行的 Jc 块，导致 10 s 后
接触约束失效、闭环摔倒。
"""

import unittest

import numpy as np
import scipy.sparse as spa

from g1_wbc.model import RobotModel
from g1_wbc.control.wbc import WholeBodyWBC


class QpAssemblyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel(settle_time=0.2)

    def test_assembled_constraints_match_dense(self):
        r = self.robot
        w = WholeBodyWBC(r)
        qpos = r.data.qpos.copy()
        qvel = np.zeros(r.model.nv)
        w.update_state(qpos, qvel)
        hands = {}
        for key in ("left_hand", "right_hand"):
            sid = r.site_ids[key]
            hands[key] = dict(
                pos=r.data.site_xpos[sid].copy(),
                vel=np.zeros(3),
                acc=np.zeros(3),
                quat=r.site_quat(key),
                omega=np.zeros(3),
                alpha=np.zeros(3),
            )
        w.solve(hands, r.data.subtree_com[0][:2].copy(), qpos[2], r.q_target)

        nx = w.nx
        A_ref = spa.vstack(
            [
                spa.csc_matrix(w._A_eq),
                spa.csc_matrix(w._G),
                -spa.identity(nx),
                spa.identity(nx),
            ],
            format="csc",
        )
        b_ref = np.concatenate([w._b_eq, w._h_ineq, -w._lb, w._ub])
        diff = (w._A - A_ref).tocoo()
        self.assertEqual(
            diff.nnz,
            0,
            (
                f"A 不一致：{diff.nnz} 项，最大 {np.abs(diff.data).max()}"
                if diff.nnz
                else ""
            ),
        )
        np.testing.assert_allclose(w._b, b_ref)


if __name__ == "__main__":
    unittest.main()
