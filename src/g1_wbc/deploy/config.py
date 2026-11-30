"""真机路径的配置。核心仿真链路不导入本模块。"""

REAL_CONTROL_HZ = 250  # 真机控制频率：Python WBC 的 p95 已超过 2 ms
REAL_KD = 0.1  # 纯力矩模式下的关节速度阻尼 [Nm/(rad/s)]
REAL_TAU_SCALE = 0.95  # 力矩安全缩放（与 QP 内上限一致）
REAL_STATE_TIMEOUT_S = 0.05  # lowstate 超时 -> FAULT
REAL_TEMP_MAX_C = 75.0  # 电机温度保护
REAL_JOINT_MARGIN_RAD = 0.02  # 软限位：越界方向力矩置零
REAL_TAU_RATE_NM_S = 8000.0  # 力矩变化率限制
