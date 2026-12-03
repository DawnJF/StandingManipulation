# 控制链路技术说明

> 本文说明 `g1_wbc` 从 **50 Hz 指令帧** 到 **DDS `LowCmd`** 的完整数据通路，以及链路上各模块的输入、输出、原理与失效边界。
> 代码位置以仓库根目录为基准。

一句话概括：

```
50 Hz 指令帧 → 250 Hz 因果参考 → 250 Hz WBC QP → LowCmd(DDS) → 500 Hz 关节 PD / 物理步
```

---

## 1. 全局架构

同一套 `CommandStream` / `Reference` / `Controller` / `Plant` 接口同时驱动 MuJoCo 与真机 G1；仿真也先把真值压成真机可得的传感器量再走估计器，因此控制器的信息集在两条路径上一致。

```mermaid
flowchart LR
  subgraph T["目标侧：指令 → 参考"]
    A["50 Hz 指令帧<br/>掌心 pos + quat · base_z"] --> B["参考层 250 Hz<br/>二阶滤波 + SLERP"]
  end
  subgraph M["实测侧：传感器 → 估计"]
    C["LowState 250 Hz<br/>29 关节 q/dq · IMU"] --> D["状态估计 250 Hz<br/>qpos 35 · CoM · 接触"]
  end
  B --> E["WBC QP 250 Hz<br/>112 维 → τ 29"]
  D --> E
  E --> F["LowCmd → DDS<br/>τ + 关节阻尼 kd"]
  F --> G["关节内环 PD 500 Hz<br/>仿真物理步 2 ms"]
```

频率时间轴（每格不是等比例，只为标出各段周期）：

```
50 Hz 源 ──零阶保持──▶ 参考层 250 Hz ──▶ WBC 250 Hz ──▶ LowCmd ≈250 Hz ──▶ PD 500 Hz
 周期 20 ms            周期 4 ms         周期 4 ms        周期 4 ms          周期 2 ms
```

---

## 2. 频率对照表

| 数字 | 出处 | 含义 | 周期 |
|---|---|---|---|
| **50 Hz** | `data/json/pico_stand.json` 的 `fps` | 指令源帧率（4386 帧 / 87.7 s） | 20 ms |
| **500 Hz** | `src/g1_wbc/config.py` 的 `SIM_TIMESTEP=0.002`；`MujocoPlant.dt` | MuJoCo 物理步长，也是核心 bench 的控制/求解频率 | 2 ms |
| **250 Hz** | `src/g1_wbc/deploy/config.py` 的 `REAL_CONTROL_HZ`；`DeploySettings.hz` | DDS 主循环、WBC 求解、状态发布 | 4 ms |
| **÷2** | `src/g1_wbc/deploy/sim.py` 的 `tick % 2 == 0` | 物理 500 Hz，`LowState` 只发布 250 Hz | 4 ms |
| **÷17** | `src/g1_wbc/deploy/sim.py` 的 `tick % 17 == 0` | **只给 viewer 渲染同步**，500/17 ≈ 29.4 Hz | 34 ms |
| **control_every** | `src/g1_wbc/control/controller.py` | 每 N 拍真解一次 QP，默认 1；=2 时求解 125 Hz、输出仍 250 Hz | 4N ms |

要点：`÷2` 与 `÷17` 都不参与控制。`÷17` 只是“不要每个物理步都渲染”；`÷2` 是因为在环回 DDS 上以 500 Hz 发布 `LowState` 会因报文与接收回调的 GIL 抢占拖出百毫秒级抖动。

---

## 3. 五个模块

### 3.1 框 1：50 Hz 指令帧

**职责**：把“人手怎么动”变成机器人坐标系下的一串离散目标。

**输入**

| 来源 | 内容 |
|---|---|
| 离线 JSON | `data/json/pico_stand.json`，15 骨骼、4386 帧、`mocap framrate = 50` |
| 在线 PICO | `PicoReceiver.latest()` 的 TCP 快照 |
| `hold` 模式 | 首帧当前手位当常量 |

**输出**：`CommandFrame`

```
t, left_pos(3), left_quat(4), right_pos(3), right_quat(4), base_z(1), torso_pitch(1)
```

标称 50 Hz，在控制侧被零阶保持成 250 Hz 的阶梯目标。

**原理**

1. **只用第 0 帧标定**：yaw 用首帧双脚连线对齐，`z_ref` / `pitch_ref` 用首帧 root / 肩中点，之后全程不重标——否则等于偷看未来数据。
2. **重定向**：源腕点相对骨盆的位置 → 机器人掌心，加固定腕→掌心偏移 41.6 mm；骨盆高度、躯干前倾跟随源 root / 肩中点。
3. **取帧公式** `searchsorted(times, t, "right") - 1`：只返回“时间戳 ≤ t 的最新一帧”，这是整条链路因果性的根。
4. **起步过渡** `StartupApproach`：2.0 s 余弦从当前手位走到首帧 + 0.6 s 保持，只用首帧、不看后续帧。缺这一步，首帧的位姿阶跃会直接把脚踢脱。

**边界**：帧龄天然 0–20 ms 锯齿；源动作速度不做任何封顶/缩放。

代码：`src/g1_wbc/command/streams.py:84-131`（`ArrayStream`）、`:134-199`（`StartupApproach`）、`src/g1_wbc/command/pico.py`

---

### 3.2 框 2：参考层 250 Hz

**职责**：把 50 Hz 阶梯变成位置/速度/加速度、姿态/角速度/角加速度都连续自洽的参考，同时给出身体目标。

**输入**

| 输入 | 说明 |
|---|---|
| `CommandFrame` | 上一框的输出 |
| `dt` | **实测**控制拍间隔，上限 30 ms |
| 首帧估计状态 | 只用于初始化 `com0 / base_z0 / head_xy0 / base_xy0 / base_quat0 / torso_quat0` |

**输出**（两路，均 250 Hz）

| 输出 | 维度 |
|---|---|
| `hands[key]` | 每手 19 维：`pos(3) vel(3) acc(3) quat(4) omega(3) alpha(3)` |
| `PostureState` | `com_ref(2) base_z_ref(1) base_xy_ref(2) base_quat_ref(4) torso_quat_ref(4) head_ref(2) head_gate(1) torso_pitch(1)` |

**原理**

1. **积分，不差分**：位置用 `a = ω²(x_tgt − p) − 2ωv`（ω=40，临界阻尼），再 `v += a·dt`、`p += v·dt`。速度与加速度是滤波器内部状态，所以 20 ms 一次的目标跳变不会变成速度脉冲。
2. **只裁内部加速度**（30 m/s²），不裁指令本身，保证不降低任务难度。
3. **姿态走 SLERP**（τ=35 ms），`ω` 由相邻拍差分并限 12 rad/s，`α` 再差分。旋转不能像平移那样二阶积分，所以采用“一阶跟随 + 差分出导数”。
4. **`dt` 用真实值**：主循环被挂起 20 ms，滤波器就推进 20 ms，不会假装只过了 4 ms，否则参考会落后真实时间。
5. **身体目标独立计算**：`base_z` / `torso_pitch` 一阶低通（0.12 / 0.10 s）；`com_ref = com0 + 0.6·(m_arm/m·z_c/g)·LP(手部加速度)`（APA，**用当前加速度，不做 t+0.15 s 预览**），最后夹进支撑多边形；`head_ref` 锁初始位置，弯腰时由 `head_gate` 淡出。

**边界**：这是整条链路唯一的时域平滑器；ω 调大更跟手但更易激发高频，WBC 内部不再做额外滤波。

代码：`src/g1_wbc/control/reference.py:88-148`（`CausalHandReference`）、`:172-253`（`HoldPosture`）、`src/g1_wbc/pipeline.py:32-63`（`make_posture`）

---

### 3.3 框 3：LowState 250 Hz

**职责**：把 DDS 报文集解析成一帧可信、带接收时间戳的传感器数据。

**输入**：`rt/lowstate`（真机，机器人自己周期发布）或 `mujoco/rt/lowstate`（仿真，250 Hz）

**输出**：`LowState`

```
stamp, q(29), dq(29), tau_est(29), quat(4, wxyz), gyro(3), acc(3),
temperature(29), tick, mode_machine, mode_pr, wireless_remote(40)
```

关节已重排到**模型序**。

**原理**

1. **只留最新一帧**：真机用 `ChannelSubscriber.Init(cb, 1)` 回调覆盖 `_latest`；仿真用 `KeepLast(1)` QoS + 每拍 `take(1)`。永不排队，因此不存在“补偿性追赶”。
2. **五道校验**：报文长度 35、CRC、全字段有限、四元数模长 0.9–1.1、`mode_machine / mode_pr` 合法。任一失败写 `invalid_reason`，接管后直接 FAULT。
3. **`tick` 单调性检查**：重复或倒序帧直接丢弃，避免状态“回退”。
4. **时间戳取接收时刻的 `perf_counter()`**：报文里没有可信发送时间，控制侧只关心“这帧到我手里多久了”。

**边界**：全链路唯一“节拍不可控”的环节；状态龄 > 50 ms 就不许出解。

代码：`src/g1_wbc/deploy/hardware.py:250-291`

---

### 3.4 框 4：状态估计 250 Hz

**职责**：补上机器人不提供的量，输出一个“模型自洽”的完整状态。

**输入**：`LowState` + 真实采样间隔 `dt`

**输出**：`RobotState`

```
qpos(35), qvel(35), base_pos(3), base_quat(4), com(3),
head_pos(3), head_quat(4), torso_quat(4),
foot_contact(2), foot_anchor(2×(3+4)), tau_est(29), stamp
```

**直读 vs 估算**

| 量 | 直读还是估算 | 依据 |
|---|---|---|
| 29 关节 `q`、`dq` | 直读 | 编码器，仅做硬件序→模型序重排 |
| IMU `quat` | 直读，但相对首帧 | `R_imu_home = R_frameᵀ·R_imu`，世界系由标称站姿定义 |
| IMU `gyro` | 直读 | 装在下身直接用；装在躯干时用模型腰角转到骨盆系 |
| `tau_est`、温度 | 直读 | 仅监控，不进控制 |
| `base_pos` | 估算 | 固定双脚运动学闭合 |
| `base_quat` | 由 IMU 换算 | `base_quat = R_imu_home·R_relᵀ`，`R_rel` 为模型骨盆→IMU 的安装/腰关节旋转 |
| 浮基线速度 / 角速度 | 差分 + 低通 | τ = 20 ms |
| CoM / 头 / 手 / 脚 | 正运动学 | 模型 + 关节角 |
| `foot_contact` | 阈值判据 | 脚 site 偏离锚点 > 40 mm 判离地 |

**原理**

1. **用“脚不动”换浮基位置**：按当前 `base_pos` 做 FK 得到双脚 site，与启动锚点比，误差取两脚平均、限幅 ±3 cm 后修回去，迭代 2 次；`reset()` 迭代 3 次收敛初值。这是不依赖足底力的唯一可观方案。
2. **姿态交给 IMU**：相对首帧，并用模型补偿腰关节，因此 IMU 装在躯干上也能得到骨盆姿态。
3. **速度只差分不积分**：不积分加速度就不会漂。
4. **`qpos` 是拼出来的，不是读出来的**：

   ```
   qpos[:3]   = base_pos（估计）
   qpos[3:7]  = base_quat（IMU 相对首帧 + 腰补偿）
   qpos[7:36] = 29 个关节角（直读，重排到模型序）
   ```

   拼完整 35 维是为了让 MuJoCo 能算 `M`、`h`、`J`、`J̇` 以及 `com` / `head` 的正运动学。

**边界**：单脚抬起/滑移时闭合假设失效，`base_pos` 会漂；这是低层接口不给足底力与浮基位姿的必然结果。

代码：`src/g1_wbc/control/observation.py:95-184`（`reset` / `update`）、`:218-240`（`_state`）

---

### 3.5 框 5：WBC QP 250 Hz

**职责**：在动力学、接触与限幅约束下，把“目标 + 实测”解成 29 个关节力矩。

**输入**

| 输入 | 维度 |
|---|---|
| `hands` | 19 × 2 |
| `PostureState` | 8 个字段 |
| `RobotState` | `qpos 35 / qvel 35 / com / 头脚手` 等 |
| 29 维关节姿态先验 | 常量，reset 时从首帧复制 |
| 模型与权重 | `M`、`h`、`J`、`J̇`、接触球几何、`config.py` 权重 |

**输出**：`τ(29)`，250 Hz；`control_every=2` 时求解 125 Hz、其余拍保持。求解失败返回 `qfrc_bias`（重力补偿），**不返回零力矩**。

QP 形式：

```
x = [q̈(35), f_c(24), τ(29), s(24)]        # 共 112 维
s.t. M q̈ + h = Sᵀτ + Jᵀ_c f_c              # 浮基动力学
     J_c q̈ + J̇_c q̇ = 0（带松弛 s）        # 双脚不滑动
     摩擦锥 μ=0.5、fz ≥ 0、CoP ∈ 收缩 10 mm 的支撑多边形
     Σfz ∈ [0.65, 1.25]·mg、力矩/加速度/关节限位
```

**原理**

1. **加速度级 + 接触力作决策变量**：接触力进入等式约束，才能表达“手臂反作用由脚底 CoP 移动吸收”。
2. **软任务的层级靠权重表态**：CoM 1e6 ≫ 手姿态 1e5 > 手位置 2e4 ≈ 骨盆 XY 2e4 > 头 1.5e4 > 足 1e4 > 躯干 3e3 > 关节先验 50/20。CoM 必须压过手，否则“用屈膝平移骨盆去够目标”这个伪解会赢。
3. **求解器**：Clarabel（CSC 结构固定，每拍只刷数值，容差 1e-6）→ 失败退 OSQP → 再失败退化重力补偿。
4. **`knee_guard`（仅仿真）**：预测未来 0.1 s 膝角，膝要伸直时给 `q̈` 加下界，消除“持续力矩下膝盖慢慢顶直”这个位置执行器特有的慢性失稳。

**边界**：p95 3.4 ms ≈ 4 ms 周期的 85%，这就是真机不能跑 500 Hz 的原因；权重顺序一旦颠倒就会出伪解。

代码：`src/g1_wbc/control/wbc.py:408-677`、`src/g1_wbc/control/controller.py:55-79`

---

## 4. 一次 4 ms 拍的执行顺序

`runner.control_step()` 严格按此顺序：

```python
frame    = stream.update(t)                       # 1. 取 <= t 的指令帧
hands    = reference.step(frame, dt)              # 2. 手部 6-DOF + 一二阶导
state    = state_fn()                             # 3. 最新 LowState → 估计状态
posture  = posture_reference.step(frame, hands, state, dt)   # 4. 身体目标
tau      = controller.step(t, hands, posture, state)         # 5. τ（可能保持上一拍）
```

第 4 步用的是**同一拍**的 `hands`，不是上一拍，所以 APA 前馈与手部目标天然对齐，不会差一个周期。

---

## 5. 从 50 Hz 到 DDS 的细节

1. **取帧**：零阶保持，同一目标在 250 Hz 下重复 5 拍，帧龄 0–20 ms 锯齿。不做插值（插值需要未来帧）。
2. **参考层**：每个控制拍用实测 `dt` 推进二阶滤波，把阶梯变成连续状态量。
3. **状态**：QoS `BestEffort + KeepLast(1)`，每拍最多取一帧，永不积压；状态龄 > 50 ms 跳过求解。
4. **跨进程**：`inbox` / `outbox` 容量 1、满则丢旧（latest-wins）。求解进程按 `_tick % control_every` 决定是否真解，但**每拍都回一包**（未求解时回保持值）。
5. **发包**：力矩模式拿到新解才 `write()`；位控模式在 `wbc` 阶段每拍重发（用当前 q/dq 重折保持的力矩）；发包前做力矩范围、关节软限位、8000 Nm/s 变化率三重限制。
6. **报文**：`LowCmd_` 固定 35 个电机槽（前 29 个 `mode=1`，后 6 个置零），逐帧 CRC，`mode_machine=5`、`mode_pr=0`；环回用 CycloneDDS，真机走 `unitree_sdk2py`。
7. **执行**：仿真端每个 2 ms 物理步用最近一帧 `LowCmd` 算 `τ = ff + kp(goal−q) + kd(goal_vel−dq)`；命令龄 > 50 ms 退化为 `−kd·q̇` 阻尼。
8. **输出层**：默认力矩模式，WBC 接管后 `kp=0`、`kd=wbc_kd`（腿腰 2.0、臂 0.5），`q` 不起作用。加 `--servo lead` 改为纯位置输出：`tau=0`，`q = q + (τ + kd·dq)/kp + lead·dq`，`kd` 复用同一组 `wbc_kd`、`lead = 0.5/hz`，`wbc` 阶段每拍用当前 q/dq 重算目标。三个前提（kd 一致、lead 半拍、目标每拍重算）见 [位控部署笔记](docs/code-guide/servo.md)。

---

## 6. 时延与看门狗

| 环节 | 量级 | 说明 |
|---|---|---|
| 源量化 | 0–20 ms，均值 ~10 ms | 50 Hz 零阶保持 |
| 参考滤波 | ~50 ms 量级时间常数 | 刻意的平滑代价（ω=40） |
| QP 求解 | 均值 3.0 ms，p95 3.4 ms | Clarabel，112 维 |
| 跨进程 + DDS | 0.5–1 ms | 环回；真机另有 UDP 段 |
| 指令保持 | 0–4 ms；QP 超时可到 10 ms+ | 位控对这项最敏感 |

| 看门狗 | 阈值 | 触发后 |
|---|---|---|
| `LowState` 时效 | 50 ms | 跳过求解；接管后 FAULT |
| WBC 解龄 | 30 ms | 区分“主循环被挂起”与“求解进程没跟上”，进 FAULT |
| 仿真端命令龄 | 50 ms | 退化为纯阻尼 |

为什么真机是 250 Hz 而不是 500：4 ms 周期里 QP 已占 3.0–3.4 ms，再叠加跨进程序列化与 Python 调度抖动，500 Hz 没有余量。把求解降到 250 Hz（循环仍 500 Hz）实测手部 RMSE 136.2 vs 134.4 mm，但关节加速度 9.58 vs 7.59 rad/s²——跟踪几乎不变、平滑度掉约 26%。要 500 Hz 需换 C++/实时线程。

---

## 7. 常见误解

| 误解 | 事实 |
|---|---|
| 控制器直接读 `qpos` 真值 | 只读 29 个关节角与 IMU；`qpos` 的浮基 6 维是拼出来的 |
| 姿态参考是测出来的 | `PostureState` 是**目标**，来自 50 Hz 指令 + 首帧估计 + 手部加速度 APA |
| 控制器输出是 `LowCmd` 的全部字段 | 力矩模式只填 `τ(29)`，`kd` 是执行层阻尼；位控模式把 τ 折进 `q` 且 `tau=0`，`kp/kd` 是伺服增益，见 [位控部署笔记](docs/code-guide/servo.md) |
| 仿真可以看真值 | `MujocoPlant` 先把真值压成传感器量；真值只写 `telemetry()["truth"]` 供评估 |
| `/17` 是控制频率 | 只是 viewer 渲染节拍 ≈29.4 Hz |
