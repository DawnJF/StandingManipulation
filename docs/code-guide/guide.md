# StandingManipulation 中文源码导读

这份导读对应仓库版本 `de44423`。先从[交互网页](site/index.html)浏览功能与数据流，再沿本文的源码链接逐步阅读。下文行号对应这个版本；修改源码后行号可能移动。

项目要完成的任务是：让 Unitree G1 在双脚支撑的条件下，用手臂、腰和腿共同跟踪双手目标位置与姿态。控制链使用模型、状态估计和全身逆动力学 QP；仓库里的 RL 日志用于评估对比，没有策略训练、奖励函数或训练循环。

使用 DDS 仿真、连接自己的仿真或走网线控制真机时，先看 [DDS 使用指南](dds.md)；纯位置输出的三个前提与真机调试清单见 [位控部署笔记](servo.md)。下面的直接仿真主循环仍是理解 WBC 的入口。文中 `G1Plant.apply()` 说明对应单进程适配层。DDS 入口由 `DdsSession` 发送命令并监督故障，WBC 子进程通过 `G1Plant.observe()` 更新估计。

## 先建立功能地图

| 你想理解的功能 | 负责的模块 | 重点读哪里 |
| --- | --- | --- |
| 读取 PICO 人体录制，转成机器人掌心目标 | [command/pico.py](../../src/g1_wbc/command/pico.py) | `PicoJsonStream`，第 87 行；`_frame`，第 128 行 |
| 保证每次只读已经到达的指令 | [command/streams.py](../../src/g1_wbc/command/streams.py) | `CommandFrame`，第 30 行；`ArrayStream.update`，第 119 行 |
| 从站姿平滑进入录制动作 | [command/streams.py](../../src/g1_wbc/command/streams.py) | `StartupApproach.update`，第 177 行 |
| 将阶梯状目标变成位置、速度、加速度参考 | [control/reference.py](../../src/g1_wbc/control/reference.py) | `CausalHandReference.step`，第 121 行 |
| 维持骨盆、躯干、头和质心参考 | [control/reference.py](../../src/g1_wbc/control/reference.py) | `HoldPosture`，第 172 行 |
| 通过关节与 IMU 推算全身状态 | [control/observation.py](../../src/g1_wbc/control/observation.py) | `FixedFootEstimator`，第 58 行 |
| 同时考虑跟踪、平衡、接触和力矩约束 | [control/wbc.py](../../src/g1_wbc/control/wbc.py) | `WholeBodyWBC.solve`，第 404 行 |
| 将计算出的关节力矩交给仿真 | [plant.py](../../src/g1_wbc/plant.py) | `MujocoPlant.apply`，第 208 行 |
| 用同一套核心逻辑连接 G1 低层接口 | [deploy/plant.py](../../src/g1_wbc/deploy/plant.py) | `G1Plant.apply`，第 158 行 |
| 统计追踪误差、姿态晃动与失败情况 | [eval/metrics.py](../../src/g1_wbc/eval/metrics.py) | `compute`，第 155 行 |

这里的“双手 6-DOF”指每只手有三个位置自由度和三个姿态自由度。身体控制输出是 29 维关节力矩；模型还带有手指，但当前主链路没有逐根手指的跟踪任务，仿真通过固定 `finger_ctrl` 保持手形。

## 按这个顺序阅读

1. **先看一个控制周期。** 阅读 [runner.py](../../src/g1_wbc/runner.py) 第 113–125 行及第 194 行，先认出“读目标、生成参考、读状态、算力矩、执行”的顺序。
2. **再看对象如何接起来。** 阅读 [pipeline.py](../../src/g1_wbc/pipeline.py) 第 72 行的 `build_runner` 和第 90 行的 `pico_pipeline`。它们负责组装，控制算法不在这里。
3. **理解目标与参考的差别。** 阅读 `CommandFrame`、`StartupApproach` 和 `CausalHandReference`。目标是输入希望到达的位置，参考是滤波器当前递推出的运动状态，实际手位则由机器人状态估计得到。
4. **理解状态从哪里来。** 阅读 `MujocoPlant.state` 和 `FixedFootEstimator.update`。控制器使用估计状态，不能直接取仿真浮基真值。
5. **最后进入求解器。** 先读 [control/controller.py](../../src/g1_wbc/control/controller.py) 第 55 行的 `step`，再读 `WholeBodyWBC.solve`。先看输入输出及任务组织，再研究矩阵块和约束。
6. **用日志核对理解。** 阅读 `eval/metrics.py` 和现有结果 JSON。最后再看 PICO TCP 遥操作、硬件接口与 FBX 数据工具。

第一次阅读不必从 `wbc.py` 第一行一直看到最后。先能回答：“这一拍的目标、参考、状态和力矩各是什么？”就已经掌握了主链路。

## 入口与功能链路图

```mermaid
flowchart TD
    A[bench.py 无窗口评估] --> P[pipeline.py 组装仿真链路]
    B[live.py MuJoCo 窗口回放] --> P
    C[pico_live.py 手柄实时输入] --> T[TeleopStream]
    D[PICO 15 骨骼 JSON] --> J[PicoJsonStream 首帧标定与逐帧重定向]
    E[definitions / trajectory 场景目标] --> S[Scene.keyframe_stream 采样为 50 Hz]
    J --> U[StartupApproach 起步过渡]
    S --> U
    U --> P
    P --> R[RealtimeRunner]
    T --> R
    R --> H[CausalHandReference + HoldPosture]
    H --> W[WbcController / WholeBodyWBC]
    W --> M[MujocoPlant]
    W --> G[G1Plant 与输出安全层]
    M --> O[关节与 IMU / FixedFootEstimator]
    G --> O
    O --> R
    R --> L[RunnerResult.log]
    L --> V[eval.metrics / RL 日志对比]
```

三种命令行入口在 [pyproject.toml](../../pyproject.toml) 的 `[project.scripts]` 中声明：`g1-wbc-bench`、`g1-wbc-live`、`g1-wbc-pico`。脚本 [scripts/bench.sh](../../scripts/bench.sh)、[scripts/viz.sh](../../scripts/viz.sh) 和 [scripts/pico.sh](../../scripts/pico.sh) 主要负责设置 `PYTHONPATH` 并转交参数。

PICO 录制回放和 PICO 手柄遥操作是两条不同的输入路径。前者读取本地 15 骨骼 JSON，经人体动作重定向生成掌心指令；后者通过 TCP 接收手柄数据，使用按下 A 时的锚点，把之后的手柄位移映射成机器人手位变化。

## 一拍控制具体做什么

下面是 [runner.py](../../src/g1_wbc/runner.py) 第 113–194 行的简化结构，省略日志字段与 viewer 代码：

```python
t = step * dt
frame = stream.update(t)
hands = reference.step(frame, dt)
state = plant.state()
posture = posture_reference.step(frame, hands, state, dt)
tau = controller.step(t, hands, posture, state)
plant.apply(tau)
# 记录这一拍的输入、参考、状态、输出及评估真值
plant.step()
```

```mermaid
sequenceDiagram
    participant R as RealtimeRunner
    participant S as CommandStream
    participant H as HandReference
    participant P as Plant
    participant B as PostureReference
    participant C as Controller
    R->>S: update(t)
    S-->>R: CommandFrame
    R->>H: step(frame, dt)
    H-->>R: 左右 HandState
    R->>P: state()
    P-->>R: 估计 RobotState
    R->>B: step(frame, hands, state, dt)
    B-->>R: PostureState
    R->>C: step(t, hands, posture, state)
    C-->>R: 29 维 tau
    R->>P: apply(tau)
    Note over R,P: 记录日志；仿真真值仅供评估
    R->>P: step()
```

`plant.apply` 负责下发当前动作；`plant.step` 负责推进仿真或者等待硬件的下一个控制周期。日志在物理推进前记录，因此日志里的状态对应当前控制拍，不是下一拍的执行结果。

`build_runner` 会先重置 Plant，用第一帧估计状态生成姿态参考和关节姿态先验。`runner.run` 再依次重置流、Plant、手部参考、姿态参考和控制器。阅读初始化代码时，注意哪些值是标称常量，哪些值来自估计器。

## 指令、参考和实际状态

| 对象 | 表达什么 | 典型字段 |
| --- | --- | --- |
| `CommandFrame` | 输入希望机器人去哪里 | `t`、左右 `pos / quat`、可选 `base_z / torso_pitch` |
| `HandState` | 滤波器当前给出的运动参考 | `pos / vel / acc / quat / omega / alpha` |
| `RobotState` | 估计器认为机器人现在在哪里 | `qpos / qvel`、骨盆、质心、头、双脚接触等 |
| `PostureState` | 为全身控制提供的站立与姿态参考 | 质心、骨盆高度、躯干姿态、头部参考等 |
| `tau` | 控制器计算的身体关节力矩 | 29 维数组，交给 Plant |

掌心位置采用世界坐标系，单位米；时间为秒；内部四元数采用 `wxyz`；角度与角速度通常是弧度及弧度每秒。指标展示才常转换为毫米和度。手柄输入的四元数处理存在 `xyzw` 到 `wxyz` 的转换，见 [pico_live.py](../../src/g1_wbc/pico_live.py) 第 213–220 行，不要把外部格式与内部格式混用。

### 50 Hz 输入如何驱动 500 Hz 控制

默认仿真步长是 `0.002 s`，见 [config.py](../../src/g1_wbc/config.py) 第 10 行。50 Hz 指令每 `0.02 s` 到达一帧，因此同一个输入目标会供参考滤波器使用约十拍。每一拍参考仍继续递推，机器人不需要等待新指令才动作。

`ArrayStream.update` 用 `searchsorted(..., side="right") - 1` 取已到达帧；`PicoJsonStream.update` 按采样率向下取整索引。这里解释的是当前正常从 `t=0` 开始的使用方式，流接口不用于任意负时间查询。

`CausalHandReference` 的位置递推来自二阶临界阻尼系统：

```text
参考加速度 = ω² × (目标位置 − 当前参考位置) − 2ω × 当前参考速度
新参考速度 = 旧参考速度 + 参考加速度 × dt
新参考位置 = 旧参考位置 + 新参考速度 × dt
```

对应 [control/reference.py](../../src/g1_wbc/control/reference.py) 第 121–147 行。默认 `ω=40 rad/s`，内部参考加速度限制为 `30 m/s²`，姿态采用 SLERP 递推。这里没有对原始录制做时间缩放；也不能把“没有修改源数据”理解为“内部参考没有滤波与限幅”。

### 首帧标定与起步

[command/pico.py](../../src/g1_wbc/command/pico.py) 第 100–108 行仅用第 0 帧确定 yaw、root 高度基准和躯干 pitch 基准。第 128–159 行将人体腕点转成机器人掌心 site 目标，并加入模型里的腕到掌心偏移。

`StartupApproach` 用已知首帧完成默认 2 秒过渡和 0.6 秒保持，之后读取源流的 `t - 2.6`。返回 `CommandFrame.t` 使用源动作时钟；日志 `t` 使用完整运行时钟，因此动作阶段的帧龄在指标里计算为 `t - startup_s - cmd_t`，不能直接用 `t - cmd_t`。

## 仿真与硬件如何共用代码

```mermaid
flowchart LR
    M[MuJoCo 完整状态] --> S[只抽取关节 q/dq 与 IMU]
    G[G1 LowState] --> E[FixedFootEstimator]
    S --> E
    E --> R[RobotState]
    R --> W[相同参考与 WBC]
    W --> T[29 维 tau]
    T --> A[MuJoCo 位置执行器反解]
    T --> B[G1 输出检查与 LowCmd]
    M -. 仅评估 .-> V[telemetry.truth / 指标]
```

| 项目 | MuJoCo 仿真 | G1 硬件 |
| --- | --- | --- |
| Plant 实现 | `MujocoPlant` | `G1Plant` |
| 默认周期 | 2 ms，500 Hz | 4 ms，250 Hz |
| 控制器可见状态 | 关节与 IMU 经固定双脚估计器计算 | `LowState` 经同一估计器计算 |
| 力矩如何执行 | 根据 PD 执行器参数反解 `ctrl`，再执行 `mj_step` | 调整关节顺序，经安全层后发送 `LowCmd` |
| 真值 | 在 `telemetry()["truth"]` 中供评估使用 | 没有仿真真值 |
| 时间推进 | 推进物理积分 | 等待下个周期；超时后重新计时 |

仿真力矩映射在 [plant.py](../../src/g1_wbc/plant.py) 第 208–225 行：利用当前关节角速度和执行器参数计算位置控制量，并裁剪到关节位置界限。因此 `tau` 与 `ctrl` 是不同量，不能拿 `ctrl` 当成力矩绘图。

硬件实现位于 [deploy/plant.py](../../src/g1_wbc/deploy/plant.py) 第 141–184 行。正常指令 `kp=0`，`kd` 默认 `0.1`，力矩经过缩放、限幅、软限位方向检查和变化率限制后发送。超时或过温检测会让该次输出的前馈 `tau` 为零；`apply` 仍设置速度阻尼，因而“前馈力矩归零”不等于所有实际电机作用力严格为零。显式 `estop` 使用 `LowCmd.zeros`。

固定双脚估计器的前提是足端相对初始锚点基本固定。浮基位置、速度和质心不是从硬件直接读到的真值，而是通过 IMU、腿运动学和模型推算。脚抬起或明显滑动时，这个假设会失效。当前链路没有完整的踏步与落脚规划，也没有足底力传感器闭环。

### 失败路径要分开看

`WbcController` 在 [control/controller.py](../../src/g1_wbc/control/controller.py) 第 71–77 行遇到求解失败时，把状态记为 `failed`，回退到模型偏置力补偿。跳过求解的拍次则重用 `_held` 力矩。

硬件 `SafetySupervisor` 的状态有 `IDLE / ENGAGED / FAULT / ESTOP`，见 [deploy/hardware.py](../../src/g1_wbc/deploy/hardware.py) 第 242–321 行。检查发生在 `G1Plant.apply` 的输出侧；当前 runner 的调用顺序中，QP 求解发生在它之前。因此不能从注释推断“发生硬件故障后主循环自动停止解 QP”。这也是阅读代码比只看 README 更准确的地方。

## 在本地运行仿真

下面命令在项目根目录执行，全部是本地仿真、查看或测试。它们不连接 G1 硬件。需要 Python 3.11 及项目依赖，依赖声明见 [pyproject.toml](../../pyproject.toml)。

```bash
# 安装项目及其声明的依赖（在你为本项目准备的 Python 环境中）
python -m pip install -e .

# 查看已有的关键帧场景
PYTHONPATH=src python -m g1_wbc.live --list

# 20 秒仿真冒烟，另存输出，保留仓库已有基线
PYTHONPATH=src python -m g1_wbc.bench --duration 20 --no-rl --out /tmp/g1-wbc-smoke.json

# PICO 录制的仿真窗口
./scripts/viz.sh

# wave 关键帧场景，循环播放
./scripts/viz.sh wave --loop

# 仓库已有回归测试
PYTHONPATH=src python -m unittest discover -s tests -v
```

`--duration 20` 包含起步的 2.6 秒，不能理解为完整 20 秒录制动作。`--no-rl` 关闭读取 RL 日志并计算对比指标。`--out` 很有用：不指定它时，PICO 评估会覆盖默认的 `results/pico_stand_causal.json`。

`--control-every N` 表示每 N 个 Plant 周期解一次 QP，其他周期保持上一力矩；默认仿真下求解频率是 `500/N Hz`。参考仍按 Plant 周期更新。`--speed` 只影响 viewer 节奏等待，不会改写源录制时间。

交互网页中的教学动画是浏览器里的概念演示，既不执行 MuJoCo，也不控制机器人。实际运行效果要由上述 Python 仿真命令验证。

## 如何正确读结果

[results/pico_stand_causal.json](../../results/pico_stand_causal.json) 是仓库已有因果基线，元数据注明：PICO 动作 87.7 秒，加起步共 90.3 秒，`bandwidth=40`、`control_every=1`。以下数值来自该文件，不表示本次文档工作重新运行过完整基线。

| 指标 | 已存结果 | 解释 |
| --- | --- | --- |
| 手世界系位置 RMSE | 40.32 mm | 实际世界坐标手位与指令比较 |
| 手 body 位置 RMSE | 162.38 mm | 实际手位转当前骨盆系，目标减初始骨盆位置；包含骨盆运动影响 |
| 手部参考位置 RMSE | 28.10 mm | 实际手位与滤波参考比较 |
| 手姿态 RMSE | 7.92° | 实际手姿态与指令姿态比较 |
| 最小质心支撑裕度 | 22.41 mm | 质心投影与支撑边界的最小裕度 |
| 足端漂移指标 | 35.02 mm | 两脚位置拼接后相对初值的向量范数最大值 |
| 最小非臂关节限位余量 | −0.89° | 已出现模型关节限位越界 |
| QP 失败计数 | 0 | 此记录中没有 `failed` 状态 |
| QP 求解 p95 | 3.39 ms | 超过 500 Hz 的 2 ms 周期预算 |
| 实时因子 | 0.487× | 这次录制运行慢于真实时间 |

这些结果说明“未摔倒”与“满足全部约束、足够实时、可以直接部署”是不同结论，不能只看一个成功标志。

[eval/metrics.py](../../src/g1_wbc/eval/metrics.py) 第 35–41 行的 `_arr` 优先读取完整的 `*_true` 仿真真值，缺失时才使用估计值。也就是说：**控制输入来自估计器，仿真评估尽量使用真值**。第 170–184 行给出了 body、reference 和 world 三种误差的计算，三者不能互换。

RL 日志的解析与比较在 [eval/rl_compare.py](../../src/g1_wbc/eval/rl_compare.py) 第 88 行。它是已录制数据的离线评估，不能据此认为当前运行链路在调用 RL policy。

### 历史资产与当前链路

README 的“旧结果状态”明确把 `pico_stand_wbc_*.json`、`best_pico_stand_500hz.json` 和旧 `scenario_metrics*.json` 等列为早期非因果管线记录，相关 JSON 有 `_invalid` 标记。不能把它们直接当成当前链路的有效对比数据。

`results/demo.gif`、`demo.mp4` 和既有图片是仓库展示资产；如果没有对应版本与生成元数据，不能仅凭文件存在就宣称它们来自当前因果基线。

`data/retarget/pico_stand.npz` 属于旧 PICO 数据路径。当前 PICO 控制直接读取 JSON。另一方面，FBX 的 `take01–take03` 缓存仍服务于场景目标，见 [fbx.py](../../src/g1_wbc/fbx.py) 第 419 行的 `build_take`、第 544 行的 `take_scenario`，以及 [scene.py](../../src/g1_wbc/scene.py) 第 48 行的 `keyframe_stream`。离线生成场景输入与控制器在线预览未来输入是两回事。

[config.py](../../src/g1_wbc/config.py) 仍留有一些 `GOV_*` 等旧配置。当前核心链路没有调用已删除的 `governor.py`，不能看到配置名称就判断功能仍在执行。查找配置用途时，应搜索它的实际引用。

## 已有测试证明了什么

| 测试文件 | 检查内容 | 阅读边界 |
| --- | --- | --- |
| [test_causality.py](../../tests/test_causality.py) | 相同历史、不同未来的流在分叉前日志一致；Array/PICO 不返回未来帧；起步只使用首帧 | 主循环日志对比使用 `_ZeroController`，并未在该测试中对真实 WBC 求解器做完整闭环因果回归 |
| [test_deploy.py](../../tests/test_deploy.py) | 关节顺序、估计器、仿真状态真值隔离、输出限幅与超时、mock 硬件 runner | mock 接口测试，不等于真机实验验证 |
| [test_wbc_qp.py](../../tests/test_wbc_qp.py) | 预组装约束与稠密参考构造的一致性 | 验证约束组装实现，不保证任意动作都可行 |
| [test_trajectory.py](../../tests/test_trajectory.py) | 起终点、左右镜像、连续性、不同速度档等 | 关注目标轨迹生成，不是稳定站立保证 |
| [test_scenarios.py](../../tests/test_scenarios.py) | 时间序列、数组匹配、时长和场景定义 | 关注场景数据一致性 |

## 带着问题回到代码

- **要换一个目标源？** 从 `CommandStream` 开始，输出同一种 `CommandFrame`，再交给现有 runner。
- **目标很抖或跟得慢？** 先对比 `cmd_pos / ref_pos / hand_pos`。指令到参考的问题看滤波器，参考到实际的问题再看状态估计、任务权重、力矩和 QP 状态。
- **机器人头部晃动大？** 查看 `HoldPosture` 的 `head_ref / head_gate` 和 WBC 头部任务，同时检查骨盆与躯干目标；不是只有手臂参与运动。
- **要理解仿真到硬件的差别？** 对照两个 Plant 的 `state / apply / step`，核心控制器无需在这里复制一份。
- **为什么不能把未来关键帧直接传给控制器？** 当前设计把因果性作为信息边界：运行时只能使用已到达的指令及历史状态。
- **看到参数却不确定是否有效？** 从引用处追踪到 runner 当前路径，避免把旧配置和历史工具混进现行架构。

完成第一遍阅读后，尝试自己用一句话解释每个对象的职责，并在 `runner.run` 中定位它出现的位置。这比先记住所有权重和矩阵维度更容易建立整体理解。
