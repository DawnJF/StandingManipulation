# Unitree G1 双手 6-DOF 追踪（因果流式 WBC）

初次阅读代码：打开 [本地交互代码导读](docs/code-guide/site/index.html)（下载后用浏览器打开，无需联网），或阅读 [中文源码导读](docs/code-guide/guide.md) 与 [核心控制图文详解](docs/code-guide/control.md)。网页使用说明见 [导读目录](docs/code-guide/README.md)。

各环节的实际频率（50 / 250 / 500 Hz、`÷2`、`÷17`）、五个模块的输入输出与 50 Hz → DDS 的完整数据通路见 [控制链路技术说明](CONTROL_PIPELINE.md)。

在 MuJoCo 中让 Unitree G1 从站立姿态出发，**双手同时追踪各自的 6-DOF 目标位姿**
（位置 + 姿态），全程双脚固定、不摔倒；腰和腿与手臂一起参与（允许弯腰、下蹲），
不使用强化学习。

本项目现在只保留一条控制链路：**50 Hz 指令流 → 因果参考 → 500 Hz 动力学 WBC →
被控对象**。控制器在时刻 `t` 只能看到时间戳 `<= t` 的指令，不使用离线规划、未来
关键帧、解析未来导数或 `t + Δ` 预览。仿真与真机共用同一份 `CommandStream` /
`Reference` / `Controller` / `Plant` 接口。

## 设计原则

1. **完全因果**：任何控制量都只能由当前与历史信息递推得到。`CommandStream.update(t)`
   保证返回帧的时间戳 `<= t`；参考层用二阶临界阻尼滤波和四元数 SLERP 递推，
   不使用样条解析导数。`tests/test_causality.py` 用“前缀相同、未来不同”的两条流
   强制验证分叉前日志逐位一致。
2. **流式数据**：PICO 50 Hz 逐帧喂入；t+1 的指令到了再跟，控制器不等待、不插值
   未来帧。指令频率（50 Hz）与控制频率（500 Hz）解耦。
3. **可上真机 / 仿真不偷看真值**：控制器只接收关节编码器 + IMU（真机
   `LowState` 的全部状态量）。浮基位姿/速度、CoM、头/手/脚位置都由
   `observation.FixedFootEstimator` 从这些量 + 模型算出来；`MujocoPlant` 也必须
   先把仿真压成同一份传感器数据再走这个估计器，仿真真值只写进日志用于评估。
   没有离线 plan 注入，没有全局样条，没有 `t+0.15 s` 预览。
4. **面向对象但不堆抽象**：`CommandStream` / `HandReference` / `PostureReference` /
   `Controller` / `Plant` 五个 ABC + 少量 dataclass；新增数据源或真机只需实现
   对应接口。
5. **不修改源数据、不做时间缩放/速度封顶/幅度裁剪**；失效（摔倒、QP 失败、足端
   滑动）如实报告。

## 架构

```text
data/json/pico_stand.json (50 Hz, 15 骨骼)
        │  PicoJsonStream：第 0 帧标定 yaw / z_ref / pitch_ref，逐帧重定向
        ▼
CommandFrame(t, 左右掌心位姿, base_z, torso_pitch)      ← 只暴露 <= t 的帧
        │  StartupApproach：2.0 s 起步 + 0.6 s 保持（只用首帧）
        ▼
CausalHandReference：二阶临界阻尼 → pos/vel/acc/quat/omega/alpha
HoldPosture：骨盆高度/躯干前倾因果低通；CoM = 初始支撑中心 + 当前手部 acc 的 APA
        ▼
WbcController：500 Hz（真机 250 Hz）接触力 + 全身逆动力学 QP
        │  状态：FixedFootEstimator(关节 q/dq + IMU 四元数/陀螺 + 模型)
        │        仿真与真机同一份代码；真值只进 telemetry 供评估
        ▼
Plant：MujocoPlant（τ → 位置伺服 → mj_step）
       G1Plant（τ → rt/lowcmd + SafetySupervisor）
```

模块：

| 文件 | 职责 |
| --- | --- |
| [command/streams.py](src/g1_wbc/command/streams.py) | `CommandFrame`、`CommandStream`、`ArrayStream`、`StartupApproach` |
| [command/pico.py](src/g1_wbc/command/pico.py) | PICO JSON → 50 Hz 因果指令流（第 0 帧标定） |
| [control/reference.py](src/g1_wbc/control/reference.py) | `CausalHandReference`、`HoldPosture`、`RobotState` |
| [control/controller.py](src/g1_wbc/control/controller.py) | `Controller` ABC、`WbcController` |
| [control/wbc.py](src/g1_wbc/control/wbc.py) | 全身逆动力学 QP（预分配约束、状态由外部注入） |
| [control/observation.py](src/g1_wbc/control/observation.py) | `SensorSample`、固定双脚浮基估计（IMU + 腿运动学，仿真/真机共用） |
| [plant.py](src/g1_wbc/plant.py) | `Plant` ABC、`MujocoPlant`（仿真也只喂传感器量） |
| [deploy/hardware.py](src/g1_wbc/deploy/hardware.py) | 官方 `unitree_hg` 低层接口、力矩/温度/超时安全层 |
| [deploy/plant.py](src/g1_wbc/deploy/plant.py) | `G1Plant`（真机），实现同一个 `Plant` 接口 |
| [runner.py](src/g1_wbc/runner.py) | 因果主循环、日志、viewer 同步 |
| [pipeline.py](src/g1_wbc/pipeline.py) | 组装仿真/真机链路 |
| [bench.py](src/g1_wbc/bench.py) | 无渲染评估 |
| [live.py](src/g1_wbc/live.py) | MuJoCo viewer 实时回放 |
| [pico_live.py](src/g1_wbc/pico_live.py) | PICO 手柄 TCP 遥操作（`--plant sim\\|g1`） |
| [eval/metrics.py](src/g1_wbc/eval/metrics.py) | 因果闭环指标 |
| [eval/rl_compare.py](src/g1_wbc/eval/rl_compare.py) | RL bodylog 解析与同口径对比 |

> 旧 `sim.py` / `realtime.py` / `metrics.py` / `governor.py` / `kin_check.py` /
> `pico_motion.py` / `demo.py` / `wbc.py`（运动学 QP）已删除。它们包含离线规划、
> 整段中位数标定、`t+0.15 s` 预览等非因果逻辑，不再参与任何评估。

## 快速开始

```bash
cd /Users/majianfei/Projects/StandingManipulation
conda activate g1wbc

# 完整因果基线（PICO 87.7 s + 2.6 s 起步，500 Hz WBC；约 0.3–0.5x 实时，随负载变化）
PYTHONPATH=src python -m g1_wbc.bench

# 20 秒冒烟
PYTHONPATH=src python -m g1_wbc.bench --duration 20 --no-rl

# 实时窗口（macOS 自动切 mjpython）
./scripts/viz.sh                 # PICO 流
./scripts/viz.sh wave --loop     # 内置关键帧场景

# PICO 手柄遥操作
./scripts/pico.sh --monitor
./scripts/pico.sh

# 测试（含因果回归）
PYTHONPATH=src python -m unittest discover -s tests -v
```

`bench` 默认写出 [results/pico_stand_causal.json](results/pico_stand_causal.json)。

## 因果性验证

`tests/test_causality.py` 构造两条 50 Hz 指令流：`t <= 1.0 s` 完全相同，之后一条向
`+y`、一条向 `-y` 分叉。分别跑 1.0 s，要求所有日志（手位、参考、关节、接触、控制
力矩）逐位相同。另有两个检查：

- `ArrayStream.update(t)` 返回帧的 `t` 必须 `<=` 查询时刻；
- `StartupApproach` 在起步阶段只使用首帧，未来分叉不影响过渡。

这三个测试通过才允许合入；它们直接对应“t 时刻不能知道未来动作”的硬约束。

## DDS 仿真与 G1 真机

DDS 仿真进程与 WBC 控制程序分别启动，连接真机时只需启动控制程序。两者默认使用 Domain 0，仿真使用 `lo` 和 `mujoco/rt/*`，真机通过指定网卡使用 `rt/*`。安装、接管操作和外部 `switch_model` 仿真兼容说明见 [DDS 使用指南](docs/code-guide/dds.md)；位控输出的三个前提、日志判读和真机首跑清单见 [位控部署笔记](docs/code-guide/servo.md)。

仿真要开两个终端，先起 MuJoCo 侧，再起控制器：

```bash
# 终端 1：DDS 仿真（MuJoCo 窗口，macOS 必须用 mjpython）
PYTHONPATH=src mjpython -m g1_wbc.deploy.sim --net lo --domain 0

# 终端 2：控制器，接仿真 DDS，回放录制动作
PYTHONPATH=src python -m g1_wbc.deploy.run --target sim --source recording --log-every 1
```

**官方接口能拿到什么**（`unitree_hg` IDL）：

| 报文 | 字段 |
| --- | --- |
| `LowState_` | `tick`、`mode_pr`、`mode_machine`、`imu_state`、`motor_state[35]`、`wireless_remote` |
| `IMUState_` | `quaternion`、`gyroscope`、`accelerometer`、`rpy`、`temperature` |
| `MotorState_` | `q`、`dq`、`ddq`、`tau_est`、`temperature[2]`、`vol`、`sensor[2]` |
| `LowCmd_` | `q`、`dq`、`tau`、`kp`、`kd`、`mode` |

**拿不到、但可以补的**（[observation.py](src/g1_wbc/control/observation.py)，仿真与真机
共用同一份代码）：

- 骨盆位置：固定双脚假设，用两只脚 site 的初始位置 + 腿运动学反解；
- 骨盆姿态：IMU 四元数相对启动帧；IMU 若装在躯干，用模型补偿腰关节；
- 骨盆速度：位置差分 + 一阶低通；角速度取 IMU 陀螺（IMU 不在骨盆时用姿态差分）；
- CoM / 头 / 手 / 脚：模型 + 关节角正运动学；
- 接触：脚 site 相对启动位置的残差阈值（0/1，每脚；没有足底力只能近似）。

世界系基准取模型里的标称站姿常量（`RobotModel.home_base`），真机流程同样要求
从标称站姿启动；估计器不读任何运行时真值。**仿真侧 `state()` 也只输出估计值**，
真值放在 `telemetry()["truth"]`，只给指标使用。

**拿不到、也补不了的**：足底接触力、摩擦系数、滑移量（G1 低层报文没有足底力）。
因此 WBC 仍按“8 点固定接触”求解，真机只能靠运动学接触判据和 CoM 裕度做降级；
一旦单脚抬起/滑移，固定双脚估计会漂移。这条限制在任务包络内可接受，超出就必须
升级为踏步/落脚规划。

DDS 看门狗检查状态时效、报文和 WBC 结果。检测到故障时，控制器记录原因，已接管时尝试短时发送阻尼，随后退出。WBC 解的默认过期阈值为 30 ms。DDS 状态检查默认 250 Hz，WBC 接管和运行阶段只在收到新解时发送 `LowCmd`。实际发包间隔由日志记录。

## 结果（`pico_stand`，因果基线）

源数据 `data/json/pico_stand.json`：真人 15 关节 PICO 录制 87.70 s、50 Hz、4386 帧。
手位取源腕相对骨盆的位置，按第 0 帧双脚连线做 yaw 对齐，加腕→掌心 41.6 mm 偏移；
骨盆高度/躯干前倾跟随源 root/肩中点。**标定只用第 0 帧**，不使用整段中位数。

运行：`PYTHONPATH=src python -m g1_wbc.bench`（500 Hz、`control_every=1`、
`bandwidth=40 rad/s`、起步 2.0 s + 保持 0.6 s）。动作窗口 0–87.7 s：

| 指标 | 因果 WBC（估计状态） | RL bodylog |
| --- | --- | --- |
| 手 body RMSE（vs 重定向掌心目标） | **162.4 mm** | 266.0 mm |
| 手世界系 RMSE（vs 指令） | **40.3 mm** | —（RL root 固定在原点，无世界系） |
| 手 RMSE（vs 因果参考） | 28.1 mm | — |
| 手姿态 RMSE | **7.92°** | 54.48° |
| 头 body pp x/y/z（骨盆系） | 282.9 / 262.3 / 101.6 mm | **227.0 / 180.2 / 54.9 mm** |
| 头 pitch pp | 67.2° | **36.1°** |
| 关节 acc RMS @31.75 Hz | **6.09 rad/s²** | 7.69 rad/s² |
| CoM 裕度最小 | +22.4 mm | — |
| 足端漂移最大 | 35.0 mm | — |
| 峰值力矩利用率 / RMS | 1.00 / 0.151 | — |
| 关节限位最小余量 | **−0.89°（越限）** | — |
| QP 失败 | 0 | — |
| QP 求解耗时 | 均值 3.0 ms，p95 3.4 ms | — |
| 指令延迟（50 Hz 帧龄） | 均值 9.0 ms | — |
| 不摔倒 | 是（base_z min 0.261 m，倾角 34.0°） | — |
| 实时因子 | 0.49x（本次全量 185 s） | — |

> 500 Hz 与 250 Hz（真机档）的全量对比、估计误差和逐项差异见
> [pico_stand 因果 WBC 评估](pico_stand_beat_rl.md)。

估计误差（估计状态 vs 仿真真值，仅仿真可算）：

| 量 | 误差 |
| --- | --- |
| 骨盆位置 | RMS 14.1 mm，最大 23.9 mm |
| 骨盆姿态 | RMS 0.03° |
| CoM | RMS 14.0 mm |
| 手 site | RMS 19.9 mm |
| 接触判据不一致 | 0.034% 的控制拍 |

> `手 body` 口径把目标放在初始骨盆系、实际放在当前骨盆系，因此包含骨盆倾斜
> （本动作峰值 34.0°）；`手世界系` 是纯追踪误差。RL 日志的 root 固定在原点，
> 只能按 body 口径比较，两者使用同一公式。

结论：

- 把控制器输入换成“真机可得的估计状态”后，结果与之前用真值的基线几乎一致
  （手 body 162.2 → 162.4 mm，头 283.2 → 282.9 mm）：本动作里固定双脚假设成立，
  估计误差只有厘米级，所以这条技术路线在本任务包络内可用。
- 因果化后手部追踪与平滑度**优于** RL 日志；头部晃动明显大于 RL——RL 的躯干/头部
  更稳，这是本项目下一步的主要差距。
- 足端漂移 35.0 mm、最低骨盆 0.261 m 是“固定双脚复现深蹲”的代价，如实列出。
- 深蹲段峰值力矩利用率 1.0（非臂关节也打满）、关节限位最小余量 **−0.89°**
  （已有腰/腿关节越过模型限位），说明该动作已超出 G1 的安全工作区。
- 旧文档中的 RL 手部 185.3 mm 使用了未落盘的另一种偏置口径；本仓库以
  `eval/rl_compare.py` 的可复现口径为准（严格 232.3 / 每手常数偏置校准 218.8 /
  掌心目标 266.0 mm）。

### 与 RL 的口径

`eval/rl_compare.py` 从 bodylog JSON 读取 `qpos/qvel/xpos/xquat/rootquat`：

- `xpos/xquat` 是世界系、root 固定在原点；29 个 body 的顺序为
  `0-5` 左腿、`6-11` 右腿、`12` pelvis、`13` waist_roll、`14` torso、
  `15-21` 左臂、`22-28` 右臂；
- 转到骨盆系：`R(rootquat)^T`；头部 = torso 位置 + torso 系下头部 mesh 偏移；
- 平滑度：qvel 重采样到 31.75 Hz 后差分；
- 手部误差：RL 腕点（含掌心偏移）与同一时刻 PICO 源腕点/重定向掌心目标比较。

头部 pp 与 pitch pp 能逐位复现旧文档的 227.0 / 180.2 / 54.9 mm 和 36.1° / 33.7°。

## 旧结果状态

`results/` 下除 `pico_stand_causal.json` 外的 `pico_stand_wbc_*.json`、
`best_pico_stand_500hz.json`、`scenario_metrics*.json` 均来自旧的“离线规划 +
解析未来导数 + 预览”管线，**非因果、不可用于对比**。保留文件仅作历史记录，
README 不再引用其数值；这些 JSON 顶层已加 `"_invalid": true` 标记。

`data/retarget/pico_stand.npz` 由旧 `pico_motion.py` 的整段中位数标定生成，现已
没有任何代码读取（新链路直接从 `data/json/pico_stand.json` 逐帧重定向），保留
仅作历史对照。

## WBC 细节（未变）

每 2 ms 求解一次加速度级 QP，决策变量：

```text
x = [q̈(35), f(8×3), τ(29), slack(8×3)]        (112 维)
```

约束：

- 浮基动力学 `M q̈ + h = Sᵀτ + Jᵀf`；
- 双脚 8 个接触点 `J_c q̈ + J̇_c q̇ = −s`（松弛权重 1e7，上限 5 m/s²）；
- 逐点摩擦锥 `|f_x|, |f_y| ≤ μ f_z`（μ = 0.5，4 面），`f_z ≥ 0`；
- 每只脚 CoP 落在 4 个接触球包围盒内（内缩 10 mm）；
- 总法向力 0.65–1.25 倍体重；关节力矩 ≤ 95% 模型上限；关节 q̈ 限幅。

软任务权重：双手位置 2.0e4、双手姿态 1.0e5、CoM 水平 1.0e6、CoM 竖直 2.0e3、
骨盆高度 5.0e2、骨盆水平 2.0e4、基座姿态 2.0e3、足端姿态 5.0e3、躯干姿态 3.0e3、
头部水平 1.5e4、关节姿态先验/速度阻尼 20–100。

平衡前馈现在只用**当前**手部参考加速度：

```text
com_ref = com_base + k_apa · (m_arm/m_total) · (h_com/g) · a_hand(t)
a_com   = ω² (com_ref − com) − 2ζω v_com,   ω = 3.2, ζ = 0.9
```

`k_apa = 0.6`；`a_hand(t)` 来自 `CausalHandReference` 的当前递推加速度，没有
`t + 0.15 s` 预览。头部水平任务锁初始位置，源动作前倾超过 15° 时按因果滤波后的
前倾角平滑降权。

力矩接口：`ctrl = q + (τ + k_v q̇) / k_p`，再按关节范围裁剪；`apply()` 不额外扣
关节阻尼（腕部只有 5 Nm 上限）。

## 已知限制

1. **头部晃动**：283/262/102 mm，大于 RL 的 227/180/55 mm。固定双脚 + 深蹲前倾
   下，头部水平任务与躯干跟随存在冲突；需要踏步/落脚规划扩大支撑面。
2. **足端漂移 35.0 mm**：固定双脚假设下的累计滑动；更大范围伸取需要踏步。
   这部分滑动会原样进估计误差（本动作骨盆位置估计最大 23.9 mm）。
3. **实时性**：本机 WBC 单步 QP 均值 2.8–3.0 ms（p95 3.4–7.1 ms，随同机负载），
   整段实时因子 0.29–0.49。p95 已超过 2 ms 控制周期，真机 500 Hz 部署需要控制器
   分核/实时线程；算力不足时用 `--control-every 2`（250 Hz）。20 s 对比：250 Hz
   手 136.2 vs 500 Hz 134.4 mm、关节 acc 9.58 vs 7.59 rad/s²——跟踪接近、
   平滑度下降约 26%，真机 250 Hz 可用但不如 500 Hz。
4. **源动作超出 G1 能力**：躯干前倾峰值 74° vs 腰部 ±29.8°，骨盆下沉 0.29 m，
   多数帧手位超出臂展；当前指标是“在不摔倒前提下尽量跟”的结果。深蹲段非臂关节
   力矩打满、关节限位最小余量 **−0.89°**，已越过模型限位。
5. **还没有建模的真机差异**：IMU 噪声/偏置、关节摩擦与回差、通信延迟、真机
   力矩模式（`kp=0, kd=0.1`）与仿真位置伺服的差异。这些不会改变控制器的信息集，
   但会让实际效果比本表更差，上机前需要系统辨识和保守包络。

## 命令行变更

旧参数 `--plan-ref/--no-plan-ref`、`--plan`、`--target mocap`、
`--controller {kinematic,balance}`、`--governor`、`--plan-kind`、`--jobs` 已删除。
现在只有：

- `bench`：`--stream {pico,keyframes}`、`--scenario`、`--duration`、`--bandwidth`、
  `--control-every`、`--no-rl`、`--out`；
- `live`：`--stream`、`--scenario`、`--loop`、`--speed`、`--bandwidth`、
  `--control-every`、`--viewer-hz`、`--no-viewer`、`--no-markers`；
- `pico_live`：`--plant {sim,g1}`、`--scale`、`--yaw`、`--monitor`、
  `--no-rotation`、`--bandwidth`、`--control-every`、`--hz`、`--net`、`--domain`、
  `--log-every`、`--viewer-hz`、`--port`。

## 文件结构

```text
src/g1_wbc/
├── config.py          # 全局配置
├── utils.py           # 四元数/多边形工具
├── command/           # 因果指令层
│   ├── streams.py     # CommandFrame/CommandStream/StartupApproach
│   └── pico.py        # PICO JSON -> 指令流
├── control/           # 控制层
│   ├── reference.py   # 因果手部/姿态参考
│   ├── observation.py # 传感器样本 + 固定双脚浮基估计（仿真/真机共用）
│   ├── wbc.py         # 动力学 WBC
│   └── controller.py  # Controller ABC + WbcController
├── plant.py           # Plant ABC + MujocoPlant
├── model.py           # 模型与索引
├── runner.py          # 因果主循环
├── pipeline.py        # PICO 组装
├── scene.py           # 关键帧场景上下文
├── definitions.py     # 关键帧场景定义
├── trajectory.py      # 关键帧目标插值（仅目标作者，无导数）
├── fbx.py             # FBX 动捕 -> 关键帧目标
├── bench.py           # 评估入口
├── live.py            # viewer 回放入口
├── pico_live.py       # PICO TCP 遥操入口（--plant sim|g1）
├── eval/              # 评估层
│   ├── metrics.py     # 因果闭环指标
│   └── rl_compare.py  # RL 对比
├── tools/             # 离线数据工具
│   └── ue_mocap.py    # UE 录制 -> 15 骨骼中转 JSON
└── deploy/            # 真机路径（核心不导入）
    ├── config.py      # 真机常量
    ├── settings.py    # DDS 部署参数（250 Hz、站姿增益、超时）
    ├── dds.py         # 话题/域/环回传输
    ├── hardware.py    # unitree_hg DDS + 安全层
    ├── plant.py       # G1Plant（实现 Plant 接口）
    ├── worker.py      # WBC 求解子进程与指令源
    ├── run.py         # DDS 控制入口（--target sim|g1）
    ├── sim.py         # MuJoCo DDS 仿真端（500 Hz 物理 / 250 Hz 状态）
    └── pipeline.py    # 真机链路组装

CONTROL_PIPELINE.md              # 控制链路技术说明（频率、模块接口、DDS 通路）

data/json/pico_stand.json        # 源数据（只读）
data/rl/bodylog_*.log            # RL 日志
results/pico_stand_causal.json   # 当前唯一有效结果
tests/test_causality.py          # 因果回归
tests/test_deploy.py             # 真机接口/估计器/安全层（mock，无需硬件）
tests/test_wbc_qp.py             # QP 约束装配回归
```

## macOS 说明

MuJoCo 被动窗口必须由 `mjpython` 启动。直接运行 `python -m g1_wbc.live` 时脚本会
自动 `exec` 切换到同目录下的 `mjpython`。若本机 Xcode 许可未接受，`mjpython` 会因
`/usr/bin/otool` 报错而崩溃，脚本会自动把
`/Library/Developer/CommandLineTools/usr/bin` 前置到 `PATH` 规避。
