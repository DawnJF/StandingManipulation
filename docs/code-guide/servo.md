# 位控（纯位置输出）部署笔记

> 记录 2026-12-02 在 G1 DDS 部署上加 `--servo` 后的一次倒地：现象、根因、修正，以及后续真机调试的检查顺序。
> 核心是一件事：**把 WBC 力矩折进 LowCmd 位置目标，有三个前提，缺一个就会翻车**。

## 0. 一句话

真机低层只有位置伺服可靠，所以位控方向没错；错的是把“模型执行器的阻尼比”当成伺服 `kd`，又假设 `kd·dq` 的反解在一拍内都成立。**`kd` 必须等于 WBC 假设的阻尼（`wbc_kd`），`lead` 是半拍，目标每拍重算。**

## 1. 输出层：torque / fold / lead

WBC 输出的是 29 维关节力矩。[run.py](../../src/g1_wbc/deploy/run.py) 支持三种下发电平：

| 模式 | `LowCmd.tau` | `LowCmd.q` | `LowCmd.kp/kd` | 用途 |
|---|---|---|---|---|
| `torque` | τ | 无效（kp=0） | 0 / `wbc_kd` | 仿真、台架、对照实验 |
| `fold` | 0 | `q + (τ + kd·dq)/kp` | 伺服增益 | 纯位置输出，不补提前量 |
| `lead` | 0 | 上式 `+ lead·dq` | 伺服增益 | 纯位置输出，补半拍（推荐） |

伺服实际出力（仿真 `machine=5` 每个物理步算一次）：

```
τ_wire = kp·(q_des − q) − kd·dq
q_des  = q + (τ + kd·dq)/kp + lead·dq
⇒ τ_wire = τ + kp·lead·dq
```

`kd·dq` 项被反解掉；不考虑 `lead` 时，当拍出力等于 τ。**“当拍”是关键词**，它依赖三个前提：

1. `kd` 是 WBC 以为的那个阻尼；
2. `lead` 取保持周期的一半；
3. `q_des` 用当前 q/dq 重算，而不是被低层按住不放。

## 2. 事故复盘

现场：`--target sim --source recording --servo fold`，250 Hz，`mode_machine=5`。
日志：`src/logs/dds/sim-20261202-214827-14250.jsonl`（`--log-every 1`）。

| 时刻（WBC 起） | 事件 |
|---|---|
| 0.00 s | `handoff` 完成，进入 `wbc` |
| 2.6 s | 录像的 `StartupApproach` 结束，真实动作开始；WBC 给出 +39/+20/+23 Nm 的髋/膝/踝前馈 |
| **2.80 s** | **倾角首次 >10°**（此时肩 pitch 还在 `+0.03 rad`，不是手臂问题） |
| 2.8–4 s | 髋力矩多次接近 ±80 Nm 的限幅，机器人前后摆到 20–34° |
| 16.2 s | 上报 `joint_range · left_shoulder_pitch q=-3.140`，**此时倾角已 74.4°** |

结论：`joint_range` 是倒地后的症状。倒地过程中 WBC 还在追世界系手目标，把手臂拽过限位才触发安全层。判断“是不是手臂导致倒地”，看倾角时间线，不要看 fault 文本。

### 2.1 为什么位控会放大这一下

`kd="model"` 用模型执行器阻尼比随 `kp` 缩放，算出来是：

| 关节 | 伺服 kp | model kd | `wbc_kd` | 8 rad/s 时的位置偏差 |
|---|---|---|---|---|
| hip_pitch | 697 | **34.6** | 2.0 | 0.397 rad |
| knee_pitch | 1100 | **20.1** | 2.0 | 0.146 rad |
| waist_pitch | 396 | **29.4** | 2.0 | 0.594 rad |
| shoulder_pitch | 198 | 7.1 | 0.5 | 0.289 rad |

满力矩的位置偏差预算只有 `servo_offset = 0.12 rad`；model kd 让 8 rad/s 时偏差到 0.4 rad，是预算的 3 倍，“位置偏差有界”这个设计前提已经破了。

更要命的是命令不是每拍都更新。现场日志里 `lowcmd_period_ms` p50 4–7 ms、p99 9–13 ms（`qp_ms` 3–4.5 ms，已接近或超过 4 ms 周期）。保持期间 `dq` 一变，`kd·Δdq` 直接变成执行器上的误差力矩：

- 腿/腰误差力矩 p99 12–47 Nm，最大 70–351 Nm（不同 run）；
- 髋多次贴限幅、整机被反复“踹”，最终失稳。

力矩模式没有这个问题：它保持的是 τ 本身，命令晚到只是“力矩旧了”，不会因为 q/dq 变化而变成另一个力矩。

## 3. 三条规则

### 3.1 `kd` 必须等于 `wbc_kd`

```python
# settings.py
servo_kd: str = "fixed"          # 腿/腰 2.0、手臂 0.5，与 wbc_kd 一致
```

`kd="model"` 只在“关节真的按模型位置跟踪”时有意义；把力矩折成位置目标时，它会让 WBC 模型的阻尼和实际执行器差一个量级。`for_robot(kd="fixed")` 直接复用 `config.SERVO_KD_LEG/ARM`，与 `DeploySettings.wbc_kd` 同源。

### 3.2 `lead` 是半拍，不是整拍

保持一拍 `T`、`dq` 不变时，误差力矩从 0 线性长到 `−kp·T·dq`，均值是 `−kp·T/2·dq`：

```
τ_wire(t) = τ* − kp·(t − t_k)·dq
平均      = τ* − kp·T/2·dq
```

- `lead = T/2`：刚好抵消，等效阻尼 = `wbc_kd`；
- `lead = 0`（`fold`）：多出 `kp·T/2` 的阻尼，250 Hz 下 knee 约 +2.2、hip +1.4 Nm·s/rad（比 `wbc_kd=2.0` 还大），腿会发“闷”；
- `lead = T`：过补偿成 **负阻尼** `−kp·T/2`，knee 约 −2.2，正好把 WBC 想要的阻尼抵消掉。

代码：`run.py` 传 `lead_s = 0.5 / settings.hz`；[bench.py](../../src/g1_wbc/bench.py) 同步。

### 3.3 目标每拍重算

力矩模式“没有新解就保持上一包”是对的；位置模式不能这样：

```python
# run.py  ACTIVE 阶段
elif result is None:
    if self.servo is None or self.stage is not Stage.ACTIVE:
        return low
    alpha = 1.0        # 用当前 q/dq 把保持的 τ 重新折成位置目标
```

否则低层会拿旧 `q_des` 对当前 q/dq 持续出力，误差正比于 `kp·Δq + kd·Δdq`。修完后 `lowcmd_period_ms` 回到 ≈4 ms，`cmd_age_ms` p99 从 5 ms 降到 0。

## 4. 日志排查表

仿真和真机都适用；先按这张表定位，再动参数。

| 症状 | 先看字段 | 判据 |
|---|---|---|
| 报 `joint_range`（肩/腕） | 用 `imu_quat` 算倾角 | 倾角 >30° 先按“已经倒了”处理，不是关节问题 |
| 站立时缓慢下沉/前倾 | `wbc_tau`、`limited` | 腿力矩长期贴限幅或 `limited` 常态非 0 |
| 高频抖、嗡嗡响 | `lowcmd_period_ms`、`cmd_age_ms` | p99 > 2× 控制周期 → 先修实时性，别调增益 |
| 一动就过冲/摆 | `q_des − q`（`last_command.q` − `q`） | 超过 `servo_offset + 0.02` → kd/lead 不对 |
| 求解跟不上 | `qp_ms`、`wbc_failures` | `qp_ms` p95 接近周期 → 降 `control_every` 或换机器 |
| 报“命令未更新” | `cmd_age_ms`、`actual_period_ms` | 先看是不是主循环被挂起（vs 求解进程慢） |

注意：位控模式下日志里的 `last_command` 是**折算后**的 LowCmd（`tau=0`、`kp/kd` 是伺服增益），要看 WBC 原始力矩用 `wbc_tau`。两者相减再加 `kp·(q_des−q) − kd·dq` 可以还原线缆上的真实力矩。

## 5. 参数怎么调

| 参数 | 默认 | 作用 | 调整方向 |
|---|---|---|---|
| `--servo` | `torque` | 输出层 | 真机用 `lead`；台架对照用 `torque` |
| `servo_offset` | 0.12 rad | `kp = τ_max / offset` | 真机噪声大 → 0.2–0.25；越小越硬、越吃延迟 |
| `servo_kd` | `fixed` | 伺服阻尼 | **不要改**；`model` 只用于位置跟踪模型本身 |
| `servo_kd_scale` | 1.0 | 阻尼倍率 | 只在真机验证过再动，先 <1 试 |
| `hz` | 250 | 主循环/求解频率 | 真机上限；仿真也别靠它掩盖 QP 超时 |
| `control_every` | 1 | 每 N 拍解一次 QP | QP 超时就 2（125 Hz），其余拍保持 |

调参顺序：**先实时性，再 kd/lead，最后 kp**。一次只动一个，每次保留 `--log-every 1` 日志，比较 `lowcmd_period_ms`、`cmd_age_ms`、`limited`、倾角四条曲线。

## 6. 真机首跑清单

1. **吊挂或台架**，先 `--servo torque` 走通接管、站立、停止，确认 WBC 和状态估计正常。
2. 确认低层执行的是 `τ + kp(q_des−q) + kd(0−dq)`：在 `--servo torque` 下给一条小幅、慢变的力矩指令，看 `tau_est` 和 q 的响应方向/量级是否一致。
3. 换 `--servo lead`，先站 30 s 不动。检查：`lowcmd_period_ms` p99 < 8 ms、`cmd_age_ms` p99 < 6 ms、`limited` 偶发、倾角 <3°。
4. 手推关节做小扰动，确认 `q_des − q` 不超过 ~0.15 rad；超过说明 kp 太小或 kd 太大。
5. 再跑 `recording` 的低速段。**倾角 >10° 立刻停**，不要等 `joint_range`。
6. 真机的低层伺服频率和延迟与仿真不同：`lead` 应该按实测的“状态龄 + 命令龄”来，而不是名义 `T/2`。首跑时记录 `cmd_age_ms` 分布，必要时把 `lead_s` 从 `0.5/hz` 调到 `0.5/hz + 平均状态龄`（目前是代码里写死的，需要时再参数化）。

## 7. 复现与 A/B

[ab_dds.py](../../scripts/ab_dds.py) 会起一个无头 `deploy/sim.py`，用脚本按键驱动 `DdsSession`（`s` 准备 → 空格启动 → 到时退出），适合在没有 GUI、没有人的时候做对照：

```bash
conda activate g1wbc
PYTHONPATH=src python scripts/ab_dds.py --servo lead --duration 15
PYTHONPATH=src python scripts/ab_dds.py --servo fold --servo-kd model   # 复现旧问题
```

脚本默认把 `command_timeout` 放宽到 0.1 s 以吸收本机调度抖动，**真机/正式仿真仍用 0.03 s**。日志落在 `logs/dds-ab/<tag>/`（已 gitignore），跑完会打印最大倾角和首次 >10° 的时刻。

同一份录像、同一台机器的对照（无头 DDS，250 Hz，15 s）：

| 配置 | 首次倾角>10° | 最大倾角 | 结果 |
|---|---|---|---|
| `torque` | — | 17.9° / 18.3° | 不倒 |
| `fold` + `model`（旧默认） | 2.73 s | 127° | 倒 |
| `fold` + `model` + 每拍重算 | 3.73 s | 128° | 仍倒 |
| `fold` + `fixed` | — | 3.3°(8 s)；25.9° / 103.6°(15 s 两次) | 2.9 s 倒地消失；14 s 激进段两次里被带倒一次 |
| `lead` + `fixed` | — | 3.3°(8 s) / 26.0°(15 s) | 不倒 |
| `lead` + `fixed` + `offset 0.24` | — | 24.1°(15 s) | 不倒，余量相近 |

现场 4 次 `fold + model` 运行全部在 **2.75–2.80 s** 越过 10°；换成 `fixed` 后这一段完全消失。剩余差距在录像后段（约 14.1 s，见第 8 节）。

## 8. 已知边界与待办

- **录像后段的激进动作**：三种模式都在约 14.1 s 出现摆动（`torque` 17.9–18.3°、位控 24–26°），触发时刻一致，说明是参考/录像本身更激进，不是位控特有；但位控的余量小一些。想更稳可以限参考速度/幅度，或进一步降 `kp`。
- **安全层**：`DdsSession.check()` 运行中只查关节范围、关节速度、温度和状态时效，倾角只在接管前检查。建议运行中也加倾角/骨盆高度阈值（例如 60°），让“倒地”以明确的 `fall` 报出来，而不是等肩关节越限（这次是 74° 才报）。
- **真机低层未知量**：伺服实际频率、`kp/kd` 是否被低层二次整形、死区/齿隙、命令延迟。`lead` 和 `kd` 的最终值必须以真机实测为准，本文的 0.5·T 只是仿真与名义时序下的最优。
- **不要用位控掩盖实时性问题**：`qp_ms` 超过控制周期时，先关 viewer/`--headless`、再考虑 `control_every=2`，而不是靠调大 `command_timeout` 让 loop 看起来正常。
- **力矩模式仍是台架与调试的第一选择**：它能直接暴露 WBC 输出是否合理；位控是最后一层适配，不是用来修 WBC 的。
