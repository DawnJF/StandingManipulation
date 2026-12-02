# 核心控制代码：从手部目标到 29 个关节力矩

本导读依据仓库版本 `de44423`。阅读时把行号当作定位提示；后续源码修改后行号可能变化。

这个项目使用模型、状态估计和二次规划完成站立双手动作跟踪。理解控制层时，可以先记住四个问题：**想让手去哪里、机器人现在在哪里、全身如何协调、执行器怎样执行**。代码分别用参考生成、状态估计、WBC 和 Plant 回答它们。

## 一拍控制实际做了什么

[runner.py](../../src/g1_wbc/runner.py) 第 113–125、194 行给出了真实调用顺序。默认仿真时间步为 0.002 s，即逻辑上的 500 Hz；这不代表 Python 程序在墙钟时间上一定能实时完成。

```mermaid
flowchart TD
    A[stream.update t\n只交付已经到达的 CommandFrame] --> B[CausalHandReference.step\n平滑双手目标并递推速度/加速度]
    C[plant.state\n编码器 + IMU + 固定双脚估计] --> D[RobotState]
    A --> E[HoldPosture.step\n骨盆/躯干/头部/质心参考]
    B --> E
    D --> E
    B --> F[WbcController.step]
    D --> F
    E --> F
    F --> G[WholeBodyWBC.solve\n求加速度、接触力、关节力矩]
    G --> H[plant.apply τ\n下发动作]
    H --> I[记录当前拍日志]
    I --> J[plant.step\n推进一拍]
    J --> C
```

主循环先计算参考，再读取估计状态，之后求力矩、执行、记录，最后推进物理系统。日志中的当前状态与这一拍发出的动作相对应。查看闭环误差时，先确认比较的是原始指令、滤波参考还是实际手位。

| 模块 | 输入 | 输出 | 先读哪里 |
| --- | --- | --- | --- |
| `CausalHandReference` | 当前指令、`dt`、内部历史状态 | 双手 `HandState` | [reference.py](../../src/g1_wbc/control/reference.py) 第 88、121 行 |
| `FixedFootEstimator` | `SensorSample`、模型、启动脚锚点 | `RobotState` | [observation.py](../../src/g1_wbc/control/observation.py) 第 61、138 行 |
| `HoldPosture` | 当前指令、手参考加速度、估计状态 | `PostureState` | [reference.py](../../src/g1_wbc/control/reference.py) 第 172、213 行 |
| `WbcController` | 手参考、姿态参考、估计状态 | 29 维力矩 `tau` | [controller.py](../../src/g1_wbc/control/controller.py) 第 55 行 |
| `WholeBodyWBC` | 上述参考与私有模型数据 | QP 解中的力矩分量 | [wbc.py](../../src/g1_wbc/control/wbc.py) 第 404 行 |
| `MujocoPlant` | 力矩 | 执行器目标、下一拍传感器样本 | [plant.py](../../src/g1_wbc/plant.py) 第 208、223 行 |

## 手参考：为什么 50 Hz 指令能交给 500 Hz 控制器

指令流在新帧到达前保持上一帧目标，但参考生成器每个控制周期都推进。它有自己的位置 `p`、速度 `v`、姿态 `q` 等历史状态，不会把输入位置阶跃直接当成机器人应当瞬间达到的位置。

[reference.py](../../src/g1_wbc/control/reference.py) 第 125–134 行的平移递推可以写成：

```text
a = ω² × (target − p) − 2ω × v
a = 范数限幅(a, max_acc)
v_new = v + a × dt
p_new = p + v_new × dt
```

这里 `ω` 是跟踪器带宽参数，默认 40 rad/s；`max_acc` 默认 30 m/s²。它是二阶临界阻尼形式，并采用新速度更新位置。增大带宽会让参考更快贴近指令，也会产生更大的加速度需求。默认 `max_speed=None`，没有启用可选速度限幅；内部加速度保护仍然存在。

姿态部分在第 136–142 行使用四元数 SLERP 逐拍靠近目标，再由相邻两拍姿态误差计算角速度，继续差分得到角加速度。当前实现对导出的角速度做范数限幅，但没有据此重新构造 SLERP 后的姿态，所以不能把 `max_omega` 理解为严格限制姿态每拍转动量的运动规划器。

```mermaid
flowchart LR
    A[保持的当前目标位置] --> B[位置误差 + 速度阻尼]
    B --> C[加速度限幅]
    C --> D[积分到速度]
    D --> E[积分到位置]
    E --> B
    D --> B
    F[保持的当前目标姿态] --> G[SLERP 递推]
    G --> H[相邻姿态差分]
    H --> I[角速度限幅与差分]
```

只看这段函数，就可以回答“因果”是什么意思：输出只依赖这一拍输入及内部历史变量，函数没有读取未来帧。输入文件可以预先存在磁盘上，但在线控制器看到的帧仍受流接口限制。

## 状态估计：机器人如何知道自己在哪里

[observation.py](../../src/g1_wbc/control/observation.py) 第 39 行定义的 `SensorSample` 包含关节角、关节速度、IMU 四元数、陀螺和时间戳。骨盆世界位置、质心和手部世界位置不是低层传感器直接提供的量，估计器用模型补出它们。

估计器的关键假设是：启动时双脚所在位置在后续保持固定。`reset()` 在第 101 行附近保存左右脚的初始位姿。`update()` 在第 138 行开始用当前关节角和 IMU 计算脚的位置，再把“当前脚位与初始脚位的差”反过来用作骨盆位置修正。

```mermaid
flowchart TB
    SIM[MuJoCo 仿真状态] --> SAMPLE[关节 q/dq + IMU\nSensorSample]
    HW[真实低层传感器] --> SAMPLE
    SAMPLE --> EST[FixedFootEstimator]
    MODEL[机器人模型 + 启动脚锚点] --> EST
    EST --> STATE[RobotState\n骨盆/质心/头部/关节估计]
    STATE --> CTRL[参考与 WBC]
    SIM -.只用于评估.-> TRUTH[telemetry truth]
    TRUTH --> METRIC[误差与指标]
```

`MujocoPlant._sensor_sample()` 先把仿真状态压缩成与硬件同类型的数据，再调用同一个估计器，见 [plant.py](../../src/g1_wbc/plant.py) 第 113–133、150–152 行。控制器没有直接读取仿真骨盆真值、足底力或者真实质心。仿真真值在 `telemetry()["truth"]` 中另存，供评估使用。

估计过程中的几项细节：

- 骨盆位置修正每轴限制为 `correction_max`，默认 0.03 m，并进行两轮运动学修正。
- 线速度由估计位置差分再低通得到；IMU 在骨盆时使用陀螺，IMU 不与骨盆刚性连接时用姿态差分估计角速度。
- 质心、头、手、脚的位置通过正运动学计算。
- `foot_contact` 是两只脚相对启动锚点的残差阈值判据，默认阈值 0.04 m；它不是足底压力传感器读数。
- 单脚抬起或实际滑移会破坏固定双脚假设。这个估计器不能被当成适用于行走和任意接触切换的通用浮基估计器。

## 姿态与平衡参考：双手动作怎样影响站姿

`HoldPosture.step()` 在 [reference.py](../../src/g1_wbc/control/reference.py) 第 213–253 行完成以下工作：

1. 对骨盆高度目标、躯干前倾角分别做一阶低通；缺少对应指令时保持标称高度和零额外前倾。
2. 取左右手当前参考水平加速度的平均值，再低通为 `apa`。
3. 用手臂质量占比、当前估计质心高度和重力，把 `apa` 映射为水平质心参考偏置。
4. 把质心参考限制在内缩后的支撑多边形内。
5. 保持初始骨盆 XY、基座姿态和头部 XY 参考；躯干前倾越大，头部水平任务权重越低。

```text
apa ← 低通((a_left_xy + a_right_xy) / 2)
com_ref ← 初始水平质心 + apa_gain × arm_mass_ratio × com_height/g × apa
com_ref ← 投影到保留安全边距的支撑多边形
head_gate ← clip(1 − |滤波后前倾角| / 15°, 0, 1)
```

G1 模型没有独立颈关节，因此“头部稳定”通过全身协调完成，而非控制颈部电机。身体大幅前倾和头部水平位置锁定可能相互冲突，`head_gate` 让该任务逐渐让步。姿态参考生成器只给出期望，最终能做到多少还取决于 QP、模型与执行器。

## WBC：把多个目标变成同一个优化问题

`WholeBodyWBC.solve()` 可以分成“计算当前模型 → 堆叠软任务 → 更新约束 → 求解 → 取力矩”五步。每一拍使用控制器自己的 `MjData`；`update_state()` 注入估计的 `qpos/qvel` 后调用 `mj_forward()`，见 [wbc.py](../../src/g1_wbc/control/wbc.py) 第 312–324 行。

### 决策变量与维度

当前模型控制 29 个身体关节：两条腿 12、腰 3、双臂 14。QP 另加 6 个浮动基座自由度；手指不进入身体 QP，而按 `finger_ctrl` 单独处理。索引定义见 [model.py](../../src/g1_wbc/model.py) 第 11–42、102–128 行。

```text
x = [q̈(35), f_contact(24), τ(29), slack(24)]
    = 35 + 8×3 + 29 + 8×3 = 112 个变量
```

双脚各有 4 个接触球，接触力按每点 XYZ 三维力建模。变量布局来自 [wbc.py](../../src/g1_wbc/control/wbc.py) 第 87–96、125–131 行。完整 MuJoCo `qpos/qvel` 还包含手指等模型自由度，因此不要把完整 `qvel` 长度与 QP 的 35 维混为一谈。

### 软任务：尽量同时满足

代码中 `add_task(A, b, w)` 用 `P += w AᵀA`、`q += −w Aᵀb` 累加二次目标，见第 452–455 行。直观上，每项希望 `A q̈` 接近目标加速度 `b`。

| 任务 | 希望实现的行为 | 代码位置 |
| --- | --- | --- |
| 双手位置与姿态 | 跟踪参考位姿、速度和加速度 | `wbc.py` 第 457–482 行 |
| 质心水平/竖直 | 把质心拉向参考，同时跟随高度变化 | 第 483–499 行 |
| 骨盆高度、XY、姿态 | 抑制过度平移和倾斜 | 第 501–511、568–576 行 |
| 足端位置与姿态 | 靠近启动脚锚点，抑制滑动 | 第 513–535 行 |
| 躯干与头部 | 跟随躯干参考，减少头部水平晃动 | 第 537–566 行 |
| 关节姿态与阻尼 | 靠近初始姿态，抑制不必要运动 | 第 578–589 行 |

例如手位置任务先构造 `a_des = a_ref + Kp(p_ref−p) + Kd(v_ref−v)`，再通过雅可比把末端加速度要求转成关节加速度要求。位置误差和期望加速度都有内部限幅。任务权重表达折中强度，并非严格的分层优先级；把某个权重增大也不能保证它在接触、力矩限制下精确完成。

### 约束：解必须符合的模型边界

```text
M q̈ + h = S τ + Jcᵀ f                     浮基动力学
Jc q̈ + J̇c q̇ + slack = 0                  带松弛的接触加速度约束
|fx| ≤ μ fz，|fy| ≤ μ fz，fz ≥ 0          四面摩擦锥近似
```

代码中的 `S` 已经是 35×29 的力矩注入矩阵，所以这里写 `S τ`；其他文献或 README 把选择矩阵定义成相反方向时会写 `Sᵀτ`，两者只是记号约定。

此外还有每脚 CoP 的 XY 包围盒内缩约束、总法向力范围、关节力矩/加速度、基座加速度与松弛量盒约束，见第 158–230、596–619 行。当前代码没有在该 QP 内加入关节角度前瞻限位；执行器目标裁剪和硬件安全层是另外的环节，不能把“目标角度被裁剪”解释为实际关节一定不越限。

接触力和接触加速度变量始终保留全部 8 个点。估计接触标志会影响脚姿态任务和总法向力约束，但不会自动把离地脚的所有点力变量清零。因此这份 WBC 仍按固定双脚任务设计。

### 求解失败与执行

```mermaid
flowchart TD
    A[组装 QP] --> B[Clarabel 求解]
    B --> C{得到有效解?}
    C -->|是| D[提取 29 维 τ]
    C -->|否| E[OSQP 回退求解]
    E --> F{得到解?}
    F -->|是| D
    F -->|否| G[WbcController 标记 failed\n返回关节偏置补偿 qfrc_bias]
    D --> H[Plant.apply]
    G --> H
```

该路径位于 [wbc.py](../../src/g1_wbc/control/wbc.py) 第 621–651 行和 [controller.py](../../src/g1_wbc/control/controller.py) 第 71–77 行。QP 失败后的偏置补偿不等于完整平衡控制，也不同于硬件安全层发生 FAULT 后的零力矩处理。

`control_every=k` 表示每隔 k 拍重新求解，其余拍返回缓存力矩。默认仿真每拍 2 ms，`k=2` 对应逻辑求解频率 250 Hz。真实墙钟调度频率还需检查循环耗时。

仿真中的实际下发函数是 [plant.py](../../src/g1_wbc/plant.py) 第 208–221 行：

```text
ctrl = q + (τ + kv × q̇) / kp
ctrl = 按关节目标范围裁剪(ctrl)
```

这样通过模型中的位置伺服实现期望力矩。裁剪后实际执行力矩可能与 QP 期望不同。`wbc.py` 底部也有 `apply()`，但它操作 WBC 的私有数据，当前 `RealtimeRunner` 使用的是 `plant.apply()`。

## 数据和单位速查

| 数据 | 形状/约定 | 单位 |
| --- | --- | --- |
| `SensorSample.q / dq` | 身体关节顺序，29 维 | rad / rad/s |
| `SensorSample.quat` | 4 维，`wxyz` | 无量纲 |
| `SensorSample.gyro` | 3 维，IMU 坐标系 | rad/s |
| `HandState.pos / vel / acc` | 各 3 维 | m / m/s / m/s² |
| `HandState.quat / omega / alpha` | 4 / 3 / 3 维，内部四元数 `wxyz` | 无量纲 / rad/s / rad/s² |
| `RobotState.qpos / qvel` | 完整 MuJoCo 模型长度，含浮基和手指 | 平移 m、转动 rad；对应速度单位 |
| `PostureState.com_ref / head_ref / base_xy_ref` | 各 2 维，XY | m |
| `base_z_ref / torso_pitch` | 标量 | m / rad |
| QP 接触点力 `f` | 8×3 | N |
| QP `tau` | 29 维 | N·m |
| QP `slack` | 8×3，接触加速度松弛 | m/s² |
| `Scenario.left_rpy_deg` | 3 维角度输入 | ° |
| `Scenario.left_quat / right_quat` | 场景作者输入，`xyzw` | 无量纲 |

场景世界系约定为 x 向前、y 向左、z 向上；见 [definitions.py](../../src/g1_wbc/definitions.py) 第 3–5 行。场景四元数与控制内部四元数顺序不同，转换边界应查调用代码，不要直接拷贝数组。

## README 与旧注释中需要核对的地方

以下是本版本静态阅读发现的差异，没有改动业务源码：

- README 的当前架构和 112 维 QP 与实现一致；`control/wbc.py` 顶部仍写 `f_c(12)`、`s(12)`，应以第 125 行实际布局的 24、24 为准。
- `wbc.py` 类注释第 51 行仍写“仿真=真值”，而 `update_state()`、`WbcController` 和 `MujocoPlant` 实际走估计状态。
- README 软任务表写质心竖直权重 `2.0e3`，当前 [config.py](../../src/g1_wbc/config.py) 第 169 行实际为 `WBC_W_COM_Z = 1.0e3`。
- README 的“不做速度封顶/幅度裁剪”针对源数据处理原则；执行代码仍有内部参考加速度保护、旋转速度输出限幅、任务误差限幅和执行器目标裁剪，应分层理解。
- `config.py` 中留有 `BAL_APA_LEAD` 等旧参数，但当前 `HoldPosture.step()` 没有使用未来预览；不能只凭常量名称推断功能仍启用。
- README 的“每 2 ms 求解”是目标周期。运行速度、QP 耗时和实时因子必须看实际测量，不能由 `dt` 推定。

## 用现有测试确认自己的理解

| 测试 | 验证的关键点 | 不应推导出的结论 |
| --- | --- | --- |
| [test_causality.py](../../tests/test_causality.py) | 相同过去、不同未来的两条流在分叉前输出相同；取帧不越过查询时刻 | 使用零控制器的因果回归不等于所有 WBC 动力学行为都已验证 |
| [test_wbc_qp.py](../../tests/test_wbc_qp.py) | 预分配稀疏约束矩阵与稠密参考逐元素一致，包含接触 `Jc` 块 | 矩阵装配正确不等于任意动作都稳定 |
| [test_deploy.py](../../tests/test_deploy.py) | mock 硬件接口、关节顺序、安全限幅、估计信息边界 | mock 通过不等于真实硬件验证完成 |
| [test_scenarios.py](../../tests/test_scenarios.py) | 时间严格递增、关键帧数组匹配、动捕保持源速度 | 场景数据结构正确不等于动作在机器人物理能力内 |

建议按 `runner.py → reference.py → controller.py → observation.py → wbc.py → plant.py` 的顺序阅读。第一次只跟踪一个变量，例如左手位置从 `frame.left_pos` 到 `HandState.pos`、手部任务、`tau`、最终 `hand_pos`，再展开质心和接触约束，会比从全部 QP 参数开始更容易建立完整认识。
