"""真机部署路径（与核心仿真链路隔离）。

- `hardware.py`：官方 `unitree_hg` DDS 收发、低层报文、安全层；
- `plant.py`：`G1Plant`，实现核心 `Plant` 接口；
- `pipeline.py`：真机链路组装。

状态估计（`FixedFootEstimator`）已经上移到核心 `g1_wbc.control.observation`：仿真与
真机必须用同一份估计代码，控制器才拿不到仿真真值。核心 `g1_wbc.*` 不导入
本包；只有 `pico_live --plant g1` 在运行时按需导入。真机实现尚未在硬件上验证。
"""

from ..control.observation import FixedFootEstimator
from .hardware import (
    LowCmd,
    LowState,
    RobotInterface,
    SafetyLimits,
    SafetyState,
    SafetySupervisor,
    UnitreeG1Interface,
)
from .pipeline import build_g1_runner
from .plant import G1Plant

__all__ = [
    "FixedFootEstimator",
    "G1Plant",
    "LowCmd",
    "LowState",
    "RobotInterface",
    "SafetyLimits",
    "SafetyState",
    "SafetySupervisor",
    "UnitreeG1Interface",
    "build_g1_runner",
]
