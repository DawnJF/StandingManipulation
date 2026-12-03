# DDS 仿真与 G1 控制

控制程序通过 `LowState` 接收关节与 IMU 数据，通过 `LowCmd` 发送关节目标、增益和前馈力矩。DDS 收发和看门狗由控制主进程负责，WBC 在子进程计算。两个进程交换最新状态和求解结果。WBC 解过期时，控制程序记录故障并退出。这个入口控制 G1 的 29 个身体关节。

| 目标 | DDS Domain | 网卡 | 命令 | 状态 |
| --- | --- | --- | --- | --- |
| MuJoCo | `0` | `lo` | `mujoco/rt/lowcmd` | `mujoco/rt/lowstate` |
| G1 | `0` | `--net` 指定的有线网卡 | `rt/lowcmd` | `rt/lowstate` |

## Conda 环境

在仓库根目录运行 `bash scripts/setup_dds.sh`。脚本创建 `g1wbc`（Python 3.11），编译 Cyclone DDS 0.10.5，安装 Python 绑定 0.10.2、固定版本的官方 `unitree_sdk2py` 及项目依赖。系统需要 Git、CMake 和 C 编译器。安装清单写入环境目录的 `g1wbc-pip-versions.txt`。

## 启动仿真和控制器

终端一运行本仓库的仿真（可加 `--headless`）。也可以在这个终端用自己的 `simulate_robot_mujoco` 替代。

```bash
conda activate g1wbc
./scripts/dds_sim.sh --config config/g1-dds.toml
```

终端二运行控制器。`hold` 保持站立，`recording` 播放录制动作，`pico` 接收 TCP 手柄输入。默认录制文件是 `data/json/pico_stand.json`，也可以通过 `--recording` 指定。`--recording-speed 0.2` 让起步过渡和录制动作都以五分之一速度播放，倍率默认是 `1.0`。

```bash
conda activate g1wbc
./scripts/dds_control.sh --target sim --source recording --config config/g1-dds.toml
```

控制端显示 `listen` 后按 `s`，等 `ready` 再按空格。`h` 保持当前目标，Esc、`q` 或 Ctrl+C 停止并退出。有遥控器数据时，`L2+↑` 准备、`R2+A` 启动 WBC、`R2+B` 保持、`L2+B` 停止。PICO 的 A 键触发手柄跟随或解除跟随。断流后保持最后目标，恢复时重新按 A 建立锚点。

## 使用 `switch_model` 仿真

`simulate_robot_mujoco -c g1_eman` 使用 `lo/domain 0` 的仿真话题。用 `--hands_type brainco_revo2` 对齐本项目默认的手部模型。若启用 `--suspension`，仿真窗口的 `R` 键解除悬挂。从双脚着地、站姿稳定的状态启动 WBC。

本地 `switch_model` 已修正 DDS 执行路径：29 自由度 G1 发布 `mode_machine=5`，执行 `tau + kp(q目标−q) + kd(dq目标−dq)`；每个物理步发布状态，替代原来的每 16 步发布。当前物理步长为 1.25 ms，实时运行时名义状态频率为 800 Hz，实际频率取决于仿真速度和运行负载。这些 C++ 修改须重新编译并重启 `simulate_robot_mujoco` 才能生效。

本仓库自带的 `deploy/sim.py` 节拍不同：物理按 500 Hz 步进，状态按 250 Hz 发布（`tick % 2`），以减半环回 DDS 报文和接收回调的 GIL 抢占；viewer 每 17 个物理步同步一次（≈29.4 Hz），不参与控制。详见 [控制链路技术说明](../../CONTROL_PIPELINE.md)。

旧版仿真没有填写 `mode_machine`，默认发 `0`，且忽略前馈 `tau`。控制端仍兼容它：`machine=0` 时将前馈折算进 PD 目标。`machine=5` 时直接发送 `tau`。不能只修改旧仿真的 mode 而不补上前馈执行。请同时只启动一个仿真状态发布者。

## 真机入口

```bash
conda activate g1wbc
./scripts/dds_control.sh --target g1 --net enp0s31f6 --source hold --config config/g1-dds.toml
```

将网卡名替换为插网线的实际接口。控制器先只读监听，收到准备键后检查 G1 29 自由度模式、状态和初始站姿，再通过 MotionSwitcher 请求接管。准备阶段从实测关节角过渡到站姿，就绪后由操作员启动 WBC。停止阶段短时发送阻尼，随后关闭 DDS。阻尼不能支撑机器人站立。

仿真和真机均支持手动停止，也会在检测到故障后结束本次控制。终端和 JSONL 日志保留退出原因。

| 状态 | 控制行为 |
| --- | --- |
| `fault` | WBC 解过期、连续三次求解失败、输出无效、计算进程退出或启动超时，以及反馈失效、超温、关节越界或命令发送失败。若已接管，尝试短时发送阻尼，随后退出，退出码为 1。 |
| `damping_stop` | 操作员停止。若已接管，短时发送阻尼后退出，退出码为 0。 |

WBC 接管和运行阶段，**力矩模式**每收到一份可用的新解才发一包 `LowCmd`。求解子进程每个控制拍都会回一包——未求解的拍回上一次的保持力矩——因此 `--control-every` 只改变 QP 求解间隔（默认 250 Hz，取 2 则 125 Hz），不改变发包节拍；发包频率仍跟随 `--hz`。两次求解之间由接收端保持上次命令。日志中的 `lowcmd_period_ms` 是最近两包成功发送的间隔，`actual_period_ms` 是控制循环间隔。

**位置模式**（`--servo fold/lead`）在 `wbc` 阶段即使没有新解也会每拍发包：它用当前 q/dq 把保持的力矩重新折成位置目标，发包频率跟满 `--hz`。否则低层会拿旧目标对当前状态持续出力，见 [位控部署笔记](servo.md)。

准备站姿和等待启动期间，位置模式使用 `stand_kp`、`stand_kd`，将前馈折进位置目标。进入 `handoff` 后，才逐步过渡到 WBC 位置伺服的增益。准备超时日志会列出角度误差和速度各自最大的关节。

`--target sim` 的 WBC 默认根据膝角和膝速预测未来 100 ms 的屈膝角，以 0.12 rad 为目标下限约束膝关节加速度。带约束的 QP 若无法求解，会撤掉这一拍的预测下限并重试。日志 `wbc_observation.knee_guard` 记录左右膝的加速度下限、求解值和是否撤掉约束。`--no-sim-knee-guard` 可用于同参数对照。

默认 WBC 解过期阈值为 30 ms，状态过期阈值为 50 ms。已接管时的阻尼阶段默认持续 0.4 秒。独立仿真进程由操作员管理。通过 `--config config/g1-dds.toml` 加载配置，其中 `command_timeout` 的单位是秒。运行参数见 [g1-dds.toml](../../config/g1-dds.toml)。`logs/dds/` 分别记录当前反馈、WBC 解和求解所用反馈的时间差。

日志还记录官方电机顺序的 `q`、`dq`、`tau_est`、`imu_quat`、`lowstate_tick`、`wbc_tau` 及最近成功发送的 `last_command` 和时间。`last_command` 是写往 DDS 的那一包（旧版 machine=0 目标值转换之前；`--servo` 时是折算后的位置目标、`tau=0`），`tau_est` 是否有效取决于仿真是否填写该字段。使用 `--log-every 1` 可逐控制循环记录，便于定位越界前的反馈与控制指令；日志记录不额外触发 LowCmd 发送。

已在外部仿真连接 DDS 并排查录制回放问题。录制回放稳定性及真机闭环尚未验收。源码可以从 [控制器](../../src/g1_wbc/deploy/run.py)、[收发适配](../../src/g1_wbc/deploy/hardware.py) 和 [MuJoCo 仿真](../../src/g1_wbc/deploy/sim.py) 开始阅读。

## 纯位置输出（`--servo`）

真机低层只有位置伺服可靠，`--servo lead` 把 WBC 力矩折进 `LowCmd` 的位置目标、`tau` 置零：`q_des = q + (τ + kd·dq)/kp + lead·dq`。默认 `servo_kd=fixed`（与 `wbc_kd` 一致）、`lead=0.5/hz`、`servo_offset=0.12 rad`。

```bash
./scripts/dds_control.sh --target g1 --net enp0s31f6 --source hold --servo lead
```

这个换算有三个前提（kd 等于 WBC 阻尼、lead 半拍、目标每拍重算），破坏任何一个都会在动作起步时把机器人推倒。2026-12-02 的一次 `--servo fold` 倒地复盘、日志字段判读、参数调整顺序和真机首跑清单都在 [位控部署笔记](servo.md)。
