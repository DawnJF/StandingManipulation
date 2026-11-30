# pico_stand 超越 RL：先修正摔倒判定，再做参考限幅与头部稳定

> **已作废（非因果管线）。**
> 本文所有数值、方案与代码路径都基于旧的 `sim.plan()` + `realtime.run()`：
> 离线规划整段关节轨迹、把 `plan_head`/`base_xy_traj` 注入 WBC、用样条解析
> 未来导数、并预览 `t+0.15 s` 的手部加速度。这些信息在真机实时控制中不可
> 获得，因此本文的 "full/soft/off" 对比与 RL 数字（如 215.8 mm、185.3 mm）
> **不能作为本项目指标**。
>
> 当前唯一有效的因果实现与结果见：
> - `README.md` 的「结果（pico_stand，因果基线）」；
> - `results/pico_stand_causal.json`；
> - 代码：`commands.py` / `pico_stream.py` / `reference.py` / `runner.py`。
>
> 本文仅保留作为历史决策记录；其中关于摔倒判定口径、RL body 系口吻的
> 部分仍被 `metrics_causal.py` / `rl_compare.py` 沿用。

## 0. 结论先行

- **当前 bench 的 FALL 判定确实是错的。** 它用 `base_z < min(0.45, plan_min − 0.08)` 当作摔倒；pico_stand 在 33.35 s 只是深蹲（base 0.349 m、head 0.602 m、底座倾角 16–27°），随后恢复到 0.713 m / 5.3°，末帧头高 1.104 m。`viz` 全程不摔是对的。
- 按您建议的“双脚离地 + 脚面不平行”口径：现有 full 日志 `ncon_min=4`、foot drift 14.3 mm、foot rotation drift 3.2°；soft+bz 为 `ncon_min=4`、foot drift 15.9 mm、foot rotation 12.7°。双脚没有同时离地，脚面接近水平，因此也不会判摔。**修正判定后 full/soft 本身都不摔，真正差距是手部与头部。**
- 修正判定后，`full` 配置**不摔**；真实差距是：
  - 全窗（0–87.7 s）手部 body RMSE 215.8 mm vs RL 185.3 mm；
  - 头部 body x/y/z 318.5 / 238.7 / 102.1 mm vs RL 227.0 / 180.2 / 54.9 mm；
  - 平滑度已经优于 RL（6.77 vs 8.60 @31.75 Hz）。
- 有效方案不是“防住假摔”，而是：**躯干世界 pitch 限幅 [0°, 30°] + 头部参考锁初始位置 + 分场景加强 head/torso/base_z + governor soft（手位直通、基座/躯干仍治理）**。手部目标仍按 JSON 原始数据，不改数据源。
- 辅助关节（肩/肘/髋/膝）作为 A/B：只在躯干限幅后手够不到的帧上，可能通过手臂冗余帮忙；默认权重 0，通过 A/B 才启用。
- 预期：手部 body RMSE 60–120 mm、头 body x 150–190 / y ≤160 / z ≤55、pitch ≤35°、物理不摔、31.75 Hz 平滑度 ≤ RL。

## 1. 摔倒判定修正（Phase 0，必须先做）

### 1.1 证据

| 时刻 | base z | head z | 底座倾角 | 说明 |
| --- | --- | --- | --- | --- |
| 33.35 s（现 FALL 触发） | 0.446 m | 0.638 m | 26.0° | 深蹲，非倒地 |
| 33.576 s（base 最低） | 0.349 m | 0.602 m | 15.9° | 深蹲最低点，头 pitch 33.1° |
| 末帧 | 0.713 m | 1.104 m | 5.3° | 已恢复直立 |
| soft+bz 的 36.196 s | 0.4226 m | — | — | CoM margin 仍为 **+35.6 mm**，没有失去平衡 |

站立时 base ≈ 0.77 m、头 ≈ 1.1 m；深蹲最低 head 0.593 m；真正倒地时头会低于 0.45 m，或双脚同时离地且脚面明显倾斜。用 base 高度单独判摔，会把“深蹲”误判为“倒”。

足底证据（现有日志）：
- full：`ncon_min=4`（至少 4 个足底接触球着地）、foot drift 14.3 mm、foot rotation drift 3.2°；脚面接近水平。
- soft+bz：`ncon_min=4`、foot drift 15.9 mm、foot rotation drift 12.7°；仍低于 30° 的“脚面不平行”阈值。
- `ncon_min=4` 已经足以排除“双脚同时离地”（总接触数 >0），但不能说明是哪只脚着地；per-foot 日志用于诊断、可视化，以及未来踏步场景。
- 因此按您的“双脚离地 + 脚面不平行”口径，现有 full/soft/off 都不是摔；Phase 0 主要补 per-foot 证据，并确认 head/base 安全网不触发。

### 1.2 新的摔倒判定（按您的口径：双脚离地 + 脚面不平行）

**先补日志**（`src/g1_wbc/realtime.py`，两个实时循环都加）：

- `log["foot_contact"]`：`[左足接触球数, 右足接触球数]`；用 `wbc._contact_state()["per_foot"]` 或等价的 `d.contact` 遍历。
- `log["foot_tilt_deg"]`：`[左足面法线相对世界 z 的夹角, 右足…]`。足 site 的 z 轴就是脚面法线（静止时与世界 z 夹角 ≈0）；用 `d.site_xmat[foot_sid].reshape(3,3)[:,2]` 与 `[0,0,1]` 的夹角。
- `log["ncon"]` 已有，但只作辅助；不能替代每只脚的计数。

**判摔**（`src/g1_wbc/metrics.py`）：

```python
fc = np.asarray(log["foot_contact"], int)          # (N,2)
ft = np.asarray(log["foot_tilt_deg"], float)       # (N,2)
foot_fall = ((fc[:,0] == 0) & (fc[:,1] == 0)
             & (ft[:,0] > 30.0) & (ft[:,1] > 30.0))
# 安全网：脚不离地的向后/向前倒
head_low = np.asarray(log["head_pos"])[:,2] < 0.45
base_high = base_tilt_deg > 60.0
bad = foot_fall | head_low | base_high
```

- 连续满足 **0.2 s** 才记为摔倒（`N = int(0.2 / dt)`，滑动窗口找第一段全 True）。
- `balance.fell` / `fall_time_s` / `fall_reason`（`"foot_air_tilt"` / `"head_low"` / `"base_tilt"`）用这个判定；`base_z_min` 保留。
- 旧的 `min(0.45, plan_min − 0.08)` 改名为 `balance.below_plan_min`（bool）、`below_plan_time_s`、`below_plan_base_z_min`，只作诊断，不再叫摔倒。
- 动作窗口：`m = (t >= pipeline.pre) & (t <= min(fall_time, pipeline.pre + pipeline.traj.duration))`；排除 1.0 s post-hold，和 RL 的 0–87.7 s 同口径。
- 该窗口同时用于新的 body 指标和 31.75 Hz 平滑度；旧的 `hand_pos_err_mm` 等字段保持原样，最终全 17 场景复算时一起刷新。
- `base_tilt_deg = degrees(arccos(clip(1 − 2(qx²+qy²), −1, 1)))`，q 为 `log["qpos"][:,3:7]`。
- 脚面阈值 30° 的依据：现有 full/soft 的 foot rotation drift 最大 12.7°，远低于 30°；真正倒地时脚面通常 >45°。若您希望更严格，可改成 45°。

### 1.3 重新基线

- 用已保存的 full 日志先离线核对（不改代码即可得出）：
  - 全窗手部 215.8 mm；头 body 318.5 / 238.7 / 102.1 mm；31.75 Hz joint acc 6.77 rad/s²；
  - 0–30.75 s 子窗：手部 231.6 mm；头 318.5 / 238.7 / 101.5 mm；acc 10.09。
- RL 同口径（修正 head geom 后）：
  - 全窗 0–87.7 s：手部 185.3 mm；头 227.0 / 180.2 / 54.9 mm；pitch pp 36.1°；acc 8.60；
  - 子窗 0–30.75 s：手部 213.6 mm；头 211.4 / 163.0 / 49.3 mm；pitch pp 33.6°；acc 10.81。
- 结论：全窗下项目手部差 RL 30 mm、头部差约 90/59/47 mm，平滑度已赢；子窗下手部差 18 mm、头部差约 107/76/52 mm。**主攻头部，手部用 soft 拉开差距。**
- 旧表里的 `FALL@33.35`、`FALL@26.89`、`FALL@36.196` 都是 base 高度假阳性；三者 `ncon_min=4`，已排除“双脚同时离地”的摔。Phase 0 只需用 per-foot/脚面倾角补证据，并确认 head/base 安全网不触发。

## 2. 当前状态与关键判断

### 2.1 已有配置（pico_stand，原始 JSON 目标）

| 配置 | 手部 | 头 body x/y/z | 物理摔倒 | 备注 |
| --- | --- | --- | --- | --- |
| `full`（默认） | 215.8 mm | 318.5 / 238.7 / 102.1 | 否（双脚着地；旧 FALL 为 base 高度假阳性） | 治理器大量保持/裁剪，手部被拖累 |
| `off` | 29.2 mm（vs 自己的原始目标） | 361 / 168 / 555（world z） | 否（ncon_min 4 已排除双脚同时离地；head/base 安全网待 Phase 0 复核） | 500 Hz acc 20.8，头 sway 更大 |
| `soft` + `WBC_W_BASE_Z=5e3`、`WBC_W_COM_Z=3e3` | 46.2 mm | 353 / 217 / 680（world） | 否（CoM margin +35.6 mm、ncon_min 4、foot rot 12.7°） | 手部最好，头仍是短板 |
| RL（全窗 / 子窗） | 185.3 / 213.6 mm | 227.0/180.2/54.9；211.4/163.0/49.3 | 否 | pitch 36.1 / 33.6；acc 8.60 / 10.81 |

### 2.2 数据侧事实

- 源 `torso_pitch_deg`：min −9.5°，中位 10.3°，75% 36.0°，95% 61.2°，max 74.3°；`>35°` 占 27.7%，`>45°` 10.1%，`>55°` 6.8%。
- 源 `base_dz`：min −0.287 m；`<−0.15 m` 占 3.0%，`<−0.20 m` 1.25%。深蹲是短时事件。
- G1 腰部 `waist_pitch` / `waist_roll` 范围 ±0.52 rad（±29.8°），`waist_yaw` ±2.618 rad。`full` 运行中腰 pitch 到 31°、roll 到 30.4°、yaw 到 61.9°，说明腰/躯干任务在和手部任务抢。
- 头部 body x 近似：`head_x ≈ 0.334·sin(waist_pitch) + 0.082·sin(waist_roll) + …`（回归残差 3.9 mm）；头 z 由 pitch/roll 的 `(1−cos)` 项贡献；头 y 由 waist yaw/roll 贡献。**限制腰 pitch/roll/yaw 是降头 sway 的直接手段。**
- 躯干限幅的手部代价（G1 初始肩点、臂长 0.433 m、骨盆按源下沉估算）：cap 30° 时左右手“够不到的距离”RMS 约 56 / 76 mm；cap 25° 约 62 / 85 mm；cap 35° 约 50 / 68 mm。即使 cap 25°，手部 RMSE 仍应明显低于 RL 185 mm。

### 2.3 关于 governor 的回答

- `full`：可达裁剪 + 速率限制 + 安全冻结/回撤，是 215.8 mm 手部误差的主因。
- `off`：手部 29 mm，但 base 到 0.287 m，头 sway 更大；`ncon_min=4` 已排除双脚离地判摔，风险主要在头 sway 与 500 Hz 抖动。
- `soft`：手位直通，基座高度/躯干仍由治理器守；这是“手跟踪 + 安全层”的折中，作为 `pico_stand` 默认。
- 最终不是“去掉 governor”，而是“手位直通 + 参考改成 G1 可行的 + 基座/躯干/头部权重加强”。

## 3. 设计

### 3.1 分场景参数（不改全局 config 默认值）

在 `Scenario` 增加可选字段（全部有默认值，不影响其余 16 个场景和现有测试）：

| 字段 | 默认 | pico_stand 初值 | 作用 |
| --- | --- | --- | --- |
| `torso_pitch_cap_deg` | 0.0（不限） | 30.0 | 躯干世界 pitch 上限 |
| `torso_pitch_floor_deg` | None（=−cap） | 0.0 | 躯干世界 pitch 下限，压掉源 −10° 后仰 |
| `base_dz_cap` | 0.0（不限） | 0.0（只在 base 跌破 0.35 或视觉塌陷时启用 0.22） | 骨盆最大下沉量 [m] |
| `head_mode` | `"plan"` | `"lock"` | 头部水平参考锁初始位置 |
| `governor` | `"full"` | `"soft"` | 场景默认治理模式 |
| `wbc` | `()` | 见 3.3 | 权重覆盖（tuple of pairs） |
| `landmark_weight` | 0.0 | 0.0（A/B 时 2e3） | 辅助关节任务权重 |
| `landmarks` | None | None（A/B 时由 npz 提供） | 辅助关节世界目标 |

对比运行（不新增场景）：`bench.py` 增加 `--torso-mode {profile,source}`，默认 `profile`。`source` 用 `dataclasses.replace(spec, torso_pitch_cap_deg=0.0, torso_pitch_floor_deg=None)` 构造，只用于“源躯干 vs 限幅”的对照；不注册第二个 `pico_stand` 场景，不改 JSON/npz。

`pico_motion.pico_scenario()` 用 `PICO_PROFILES["pico_stand"]` 统一给出，避免散落。

### 3.2 参考限幅（轨迹层，规划与实时共用）

修改 `src/g1_wbc/trajectory.py`：

- `__init__` 读取 `torso_pitch_cap_deg` / `torso_pitch_floor_deg`，转弧度保存。
- `torso_pitch(t)`：spline 返回值做 `np.clip` 到 `[floor, cap]`。`torso_quat(t)` 已调用 `torso_pitch(t)`，因此 `plan_kinematic` 与 `realtime` 自动一致；`realtime` 的 `lean = abs(pipe.traj.torso_pitch(tt)[0])` 也用限幅后的值。
- `base_z(t)`：返回 `max(z0 + dz, z0 − base_dz_cap)`；`base_dz_cap=0.0` 时行为不变。
- 手部目标完全不动：`pico_motion._build_raw` 的手位仍按原始 `base_dz` 生成，`npz` 不因限幅而重建。
- 说明：修正假摔后，深蹲到 0.35 m 本身不算倒；`base_dz_cap` 只作为视觉/余量保险，不再作为“防摔”硬条件。
- 对照口径：`--torso-mode source` 时 cap/floor 置 0，其他权重/头模式/governor 保持同一套，确保只比较“躯干参考”一个变量。

### 3.3 分场景 WBC 权重

修改 `src/g1_wbc/wbc_dyn.py` 的 `WholeBodyWBC.solve(...)`：

- 新增 `weights: dict | None = None`；内部 `def w(name, default): return float(weights.get(name, default)) if weights else default`。
- 权重改读 `w(...)`：`hand_pos` / `hand_rot`、`com` / `com_z`、`base_z` / `base_xy`、`torso` / `head_pos` / `head_y_scale`、`base_orient` / `foot_pos` / `foot_orient`。
- 默认值全部等于现有 `config.WBC_*`，其余场景行为不变。
- `pico_stand` 初值：

```python
wbc=(("base_z", 1.0e4),
     ("com_z", 5.0e3),
     ("head_pos", 3.0e4),
     ("head_y_scale", 1.0),
     ("torso", 3.0e3),
     ("base_orient", 2.0e3))
```

`WBC_W_COM`（水平，1e6）、手部 2e4/1e5、脚 1e4 保持不变，避免重演“2e4 base_orient + 1e4 torso 导致 margin −522 mm”的失稳。

### 3.4 头部模式

修改 `src/g1_wbc/realtime.py` 的 `_run_wbc` 头部参考段（约 L803–818）：

- `pipe.spec.head_mode == "lock"`：`head_ref = head_ref0`，`head_gate = 1.0`，不再按 `WBC_HEAD_FOLLOW_DEG` 过渡到规划头。
- 否则保持现有 `plan` 逻辑。
- 这样头部任务会主动抑制 waist pitch/roll/yaw，与躯干限幅形成“参考 + 反馈”双保险。

### 3.5 governor 默认值解析

- `realtime.run(..., governor=None)`：不再硬编码 `"full"`；`_run_wbc` 内 `gov_mode = governor if governor is not None else getattr(pipe.spec, "governor", "full")`。
- `bench.py`：`--governor-mode` 增加 `auto` 并设为默认；`evaluate(..., governor=None)` 在 `pipe = DemoPipeline(key)` 后解析场景默认值，`res["governor_mode"]` 记录实际模式。
- 显式 `full/soft/off` 仍可覆盖，便于 A/B。

### 3.6 指标口径对齐（bench 自包含）

修改 `src/g1_wbc/metrics.py` 和 `src/g1_wbc/realtime.py`：

- `realtime` 新增 `foot_contact` / `foot_tilt_deg` 日志（见 1.2）。
- `metrics` 按 1.2 修正摔倒判定和动作窗口。
- 新增 `source.hand_pos_err_body_rmse_mm`：目标 body = `hand_pos_raw[:, :3] − log["base_pos"][0]`；实际 body = `R_base^T (hand_pos − base_pos)`，左右合成 `sqrt(0.5*(l²+r²))`。
- `_head_metrics` 新增 `body_x_pp_mm` / `body_y_pp_mm` / `body_z_pp_mm`（同一 `R_base^T`；保留 world 字段）。
- `smoothness` 新增 `joint_acc_rms_31_75hz` / `palm_acc_rms_31_75hz`（动作窗口内 `np.interp` 重采样到 31.75 Hz 后差分）。
- 只加字段/改判定，不改旧字段含义；最终全 17 场景复算刷新。

### 3.7 辅助关节（Phase 3，A/B，默认关闭）

目的：验证“手以外关节位置”能否在躯干限幅后恢复手部可达性。默认 `landmark_weight=0.0`。

- 数据（`pico_motion._build_raw`，启用时写入 npz）：
  - 源 `la_l/la_r`（肘）、`calf_l/calf_r`（膝），相对父骨骼位移：`p_elbow_rel = pos[la] − pos[ua]`、`p_knee_rel = pos[calf] − pos[thigh]`，转到 yaw 对齐身体系。
  - 参考帧 `t0`（现有 `mask` 中位帧）标定：`target(t) = p_robot0 + (p_src(t) − p_src(t0))`，`p_robot0` 是 G1 初始姿态对应 body 位置（相对初始 base）。
  - 写入 `landmarks` / `landmark_names`；`pico_scenario` 转 tuple。
- 轨迹：每个 landmark 一条 `ClampedCubicSpline`，`landmark_at(t)`；`landmark_weight=0` 时不建。
- WBC：`solve(..., landmarks=None, landmark_weight=0.0)`；body id 用 `left_elbow_pitch_link` / `right_elbow_pitch_link` / `left_knee_pitch_link` / `right_knee_pitch_link`（可选 `*_shoulder_pitch_link`、`*_hip_pitch_link`）；在 `d.xpos[bid]` 处 `mj_jac` / `mj_jacDot`，PD `kp=100, kd=10`，权重 2e3（手部 2e4 的 1/10），加在手部任务之后、CoM 之前。
- A/B 判据：相对 0 权重，手部 body RMSE 改善 ≥10% 或头 sway 改善 ≥5%，且 `fell` / `margin_min` / `torque.max_util` 不变差，才保留。

## 4. 实验顺序与参数

每轮：

```bash
cd /Users/majianfei/Projects/StandingManipulation
PYTHONPATH=src /Users/majianfei/miniconda3/envs/g1wbc/bin/python -m g1_wbc.bench \
  --scenario pico_stand --governor-mode auto --jobs 1 \
  --out /tmp/bench_pico_<tag>.json
```

### Phase 0：修正判定 + 重新基线（必须）

> Phase 0 的 `full` / `soft` / `off` 用 `--governor-mode` **显式指定**；否则场景默认 `soft` 会把 `full` 基线覆盖掉。Phase 1 起再用 `auto`。

- 实现 1.2 的每脚接触/脚面倾角日志、物理摔倒判定、动作窗口、body/31.75 Hz 指标。
- 先用 `full` 跑一轮确认：物理 `fell=false`，`below_plan_min=true`（33 s 深蹲），手部 215.8、头 318/239/102、acc31 6.77；同时打印 `foot_contact` / `foot_tilt_deg` 的最小值/峰值，确认“深蹲时双脚着地且脚面接近水平”。
- 再用 `soft` + 现有 base_z 5e3 跑一轮确认：手部 46 mm、CoM margin 正、物理不摔；头仍是短板。
- 再用 `off` 跑一轮，用 per-foot/脚面倾角/head/base 安全网复核 26.89 s；`ncon_min=4` 已说明不是“双脚同时离地”的摔。
- 更新 README 的“不倒地”叙述：删除 `FALL@33.35 s` 的误导性结论，改为“33 s 深蹲到 0.349 m 后恢复直立；按双脚离地 + 脚面不平行判定不摔”，并附每脚接触/脚面倾角证据。

### Phase 1：参考限幅 + 权重（主实验）

`cap=30, floor=0, base_dz_cap=0, head_mode=lock, governor=soft`
`wbc: base_z=1e4, com_z=5e3, head_pos=3e4, head_y_scale=1.0, torso=3e3, base_orient=2e3`

同一套权重下再跑 `--torso-mode source`（cap/floor=0）作为对照；两份结果并排报告，证明限幅带来的头部改善和手部代价。

### Phase 2：按失败项单变量微调

| 现象 | 调整 |
| --- | --- |
| 头 body y > 160 | `head_y_scale` 1.0→1.5，`head_pos` 3e4→4e4 |
| 头 body y 仍大且 waist yaw/roll 饱和 | `torso` 3e3→5e3（不要到 1e4） |
| 头 body x > 190 或 z > 55 | `cap` 30→25 |
| 手部 body RMSE > 150 | `cap` 30→35；仍不行则 `base_z` 回到 8e3 |
| base 跌破 0.35 m 或视觉塌陷 | `base_dz_cap` 0→0.22（只作为余量保险） |
| 31.75 Hz joint acc > 8.60（全窗） | soft 模式下只把 `hand_ref` 的 `acc/omega/alpha` 用 governor 限幅值，位置仍直通 |

### Phase 3：辅助关节 A/B（仅当 Phase 1/2 仍有一项不达标）

`cap` 取最终值，`landmark_weight=0` vs `2e3` 各一轮，按 3.7 判据决定。

### Phase 4：踏步（本计划不做）

只有固定双脚 + 上述全部手段仍无法同时满足手/头/不摔时，才升级踏步；本轮不实现。

### 通过标准（动作窗口，物理判定）

- `balance.fell == false` 且 `fall_reason is None`；`balance.below_plan_min` 允许为 true（诊断项）。
- `source.hand_pos_err_body_rmse_mm ≤ 150`（目标 ≤120；RL 全窗 185 / 子窗 214）。
- `hand_rot_err_deg.rmse ≤ 12°`（RL 29.4），目标 ≤8°。
- `head.body_x_pp_mm ≤ 210`（RL 全窗 227 / 子窗 211），目标 ≤190。
- `head.body_y_pp_mm ≤ 170`（RL 180 / 163），目标 ≤160。
- `head.body_z_pp_mm ≤ 55`（RL 55 / 49）。
- `head.pitch_pp_deg ≤ 36`（RL 36.1 / 33.6）。
- `smoothness.joint_acc_rms_31_75hz ≤ 8.60`（全窗 RL），子窗 ≤10.81；`palm_acc_rms_31_75hz` 左右均 ≤ 9.55 / 11.56。
- `margin_min_m > 0`、`foot_drift_max_mm ≤ 20`、`realtime.controller_failures == 0`。

## 5. 涉及文件

| 文件 | 改动 |
| --- | --- |
| `src/g1_wbc/metrics.py` | 双脚离地 + 脚面不平行判摔，head/base 安全网；`below_plan_min` 诊断；动作窗口；body hand/head；31.75 Hz 平滑度 |
| `src/g1_wbc/scenarios.py` | `Scenario` 增加 3.1 的可选字段（全部有默认值） |
| `src/g1_wbc/pico_motion.py` | `pico_scenario()` 传入 profile；Phase 3 写 `landmarks` |
| `src/g1_wbc/trajectory.py` | `torso_pitch()` 限幅；`base_z()` 下限；Phase 3 的 `landmark_at()` |
| `src/g1_wbc/realtime.py` | `foot_contact` / `foot_tilt_deg` 日志；`head_mode` 分支；`run()` 不把 `None` 映射成 full；传 `weights` / `landmarks` |
| `src/g1_wbc/wbc_dyn.py` | `solve(..., weights=None, landmarks=None, landmark_weight=0.0)`；权重改 `w()`；可选 body 位置任务 |
| `src/g1_wbc/bench.py` | `--governor-mode auto` 默认；`--torso-mode {profile,source}`；解析场景默认；输出实际 `governor_mode` / `torso_mode` / `torso_cap_deg` |
| `tests/test_trajectory.py` | 新增 1 个测试：`torso_pitch` 不越过 cap/floor、`base_z` 不低于 `z0−cap`（用 `_StubRobot`） |
| `tests/test_metrics.py` | 新增/扩展：深蹲（双脚着地且脚面水平）不判摔、双脚离地 + 脚面 >30° 判摔、head/base 安全网、动作窗口边界（可选，若现有测试结构不便则并入现有文件） |
| `README.md` | 修正 PICO 章节：假摔说明、governor 回答、参考限幅、**限幅/源躯干/RL 三列对比表**、辅助关节 A/B 结论 |
| `results/scenario_metrics_wbc.json` | 最终全 17 场景复算后整体刷新（含新的 `pico_stand`） |

不修改：
- `data/json/pico_stand.json`、`data/retarget/pico_stand.npz` 的手部目标（Phase 3 只追加 landmark 字段）
- `config.py` 全局默认值（实验仅通过场景 profile）
- 其他 16 个场景的参考定义（它们的指标会因动作窗口修正而统一刷新，不是单独改）

## 6. 验证步骤

1. 单元测试：`./scripts/test.sh`（或 `PYTHONPATH=src /Users/majianfei/miniconda3/envs/g1wbc/bin/python -m pytest tests -q`），确认 `test_scenarios` / `test_trajectory` / `test_realtime` / `test_governor` 全绿，新增判定/限幅测试通过。
2. Phase 0 基线：显式 `--governor-mode full` / `soft` / `off` 各跑一轮，确认物理 `fell=false`、`below_plan_min` 在 33 s 为 true、body/31.75 字段与离线核对一致；同时打印每脚 `foot_contact` / `foot_tilt_deg`，确认深蹲时双脚着地且脚面 <30°。
3. Phase 1/2：按第 4 节跑 `/tmp/bench_pico_<tag>.json`，逐项对照通过标准；同一套权重再跑 `--torso-mode source`，把“限幅 / 源躯干 / RL”三列并排比较。
4. 视觉冒烟：`./scripts/viz.sh --scenario pico_stand`，确认深蹲/恢复自然、无穿地/散架；不用于指标。
5. 最终一致性：
   - 跑全 17 场景（`--jobs 4`，约 9–15 分钟），刷新 `results/scenario_metrics_wbc.json`。
   - 更新 `README.md`：三列对比表（限幅 / 源躯干 / RL，全窗与子窗）、假摔修正说明、governor 回答、辅助关节 A/B 结果。
   - 最终回答给出四项指标对比、复现命令、以及“off/soft/full 怎么选”的结论。

## 7. 假设与风险

- **假设**：RL 数字来自用户提供的 `bodylog_data_2026-11-26_16-12-24.log`，不改动该文件；对比窗口为同源 0–87.7 s（主）和 0–30.75 s（子窗）。
- **风险 1**：双脚离地 + 脚面不平行阈值（30°、0.2 s）需要校准；先用 full/soft/off 日志确认深蹲不判摔，再用一个故意倒地的短测试确认能判出。脚不离地的倒地由 head<0.45 / base tilt>60° 安全网兜底。
- **风险 2**：躯干 cap 30° 会让 6 次深蹲帧的手部目标变远；几何估算手部 body RMSE 约 60–120 mm，仍低于 RL 185；若超过 150，按 Phase 2 放宽到 35。
- **风险 3**：加强 head/torso 可能与手部任务冲突；只做单变量小步加（head 3e4、torso 最多 5e3），监控 margin/QP，避免重演 2e4/1e4 的失稳。
- **风险 4**：辅助关节若与限幅后的躯干参考矛盾，可能把躯干拉回去；A/B 不通过就保持 0。
- **风险 5**：动作窗口修正会改变其余 16 个场景的指标小数；最终统一复算并在 README 注明口径，保持项目一致。
