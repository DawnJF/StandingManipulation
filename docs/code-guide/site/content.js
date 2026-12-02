/* 手工核对源码的中文导读；无需网络或模块加载器。 */
window.GUIDE_CONTENT = {
  modules: [
    {
      id: "bench", title: "评估入口：从一次实验开始", layer: "入口",
      path: "src/g1_wbc/bench.py", line: 29,
      summary: "选择指令源、组装闭环、运行仿真，并把指标保存成 JSON。",
      input: "CLI 参数：stream、scenario、duration、bandwidth、control_every",
      output: "闭环运行指标与 results 下的 JSON 文件",
      detail: [
        "evaluate() 是最容易读懂的起点：PICO 分支创建 RobotModel 并调用 pico_pipeline；关键帧分支创建 Scene，取出它生成的指令流。两条分支最终汇入 build_runner。",
        "runner.run() 完成时间循环后，compute() 从日志计算跟踪、平衡、平滑度、求解耗时等指标。可选的 rl_compare 只读取已有 RL 日志作对照，这里没有训练策略网络。",
        "--duration 包含起步过渡时间。默认起步为 2.0 秒移动加 0.6 秒保持；若只跑 2 秒，就还没进入动作区间。试验时用 --out 指定新文件，避免覆盖仓库保留的因果基线。",
        "想看窗口再读 live.py:65；它使用同一控制链路，额外处理 viewer、循环播放和回放速度。控制步长与墙钟播放速度是两件事。"
      ],
      pitfall: "results/pico_stand_causal.json 是仓库已有实验结果，不代表当前电脑已经重跑成功。",
      readNext: ["pipeline", "runner", "metrics"]
    },
    {
      id: "pipeline", title: "装配层：把零件接成闭环", layer: "入口",
      path: "src/g1_wbc/pipeline.py", line: 72,
      summary: "把 Plant、手部参考、姿态参考和 WbcController 注入 RealtimeRunner。",
      input: "RobotModel、CommandStream，以及带宽和求解间隔",
      output: "配置完成的 RealtimeRunner",
      detail: [
        "build_runner() 默认创建 MujocoPlant，也允许传入符合 Plant 接口的对象。它先 reset 并获取估计状态，再用这个状态构造姿态参考和关节姿态先验。",
        "make_reference() 配置 CausalHandReference：默认带宽 40 rad/s，不设置手部速度上限，但设置参考加速度范数上限。make_posture() 从估计状态和支撑多边形构造 HoldPosture。",
        "pico_pipeline() 专管输入端：PicoJsonStream 负责重定向，StartupApproach 负责首帧起步。真机装配文件在 deploy/pipeline.py，最终共用同一个 RealtimeRunner。"
      ],
      pitfall: "装配函数不负责每拍运算；要理解执行先后，继续看 runner.run()。",
      readNext: ["runner", "reference", "plant"]
    },
    {
      id: "runner", title: "主循环：每个控制拍发生什么", layer: "入口",
      path: "src/g1_wbc/runner.py", line: 113,
      summary: "按固定顺序取指令、生成参考、读取估计、求力矩、执行、记日志、推进。",
      input: "五个协作对象：stream、reference、posture、controller、plant",
      output: "RunnerResult：日志、状态列表、步数、耗时和起步时长",
      detail: [
        "run() 先重置各组件，然后令 t = step × plant.dt。每拍顺序是 stream.update(t) → reference.step(frame, dt) → plant.state() → posture.step(...) → controller.step(...) → plant.apply(tau)。",
        "日志在 apply() 后、plant.step() 前记录。因此这一行日志描述当前状态及本拍将要施加的动作，不是动作推进之后的新状态。plant.step() 才让仿真或真机时钟前进。",
        "控制器用 state 里的估计量。telemetry() 若提供 truth，runner 会额外保存 *_true 字段供评估；这些字段不回流进控制器。",
        "默认仿真步长 0.002 秒。日志抽样 log_every 与控制求解间隔 control_every 属于不同层，不应把少记日志理解为少执行控制。"
      ],
      pitfall: "这是因果时序编排器，不是强化学习的 rollout 或梯度更新循环。",
      readNext: ["streams", "reference", "observation", "controller"]
    },
    {
      id: "streams", title: "指令接口：现在能看到哪一帧", layer: "指令",
      path: "src/g1_wbc/command/streams.py", line: 33,
      summary: "用 CommandFrame 统一双手目标，并通过 update(t) 控制帧的可见时刻。",
      input: "查询时刻 t；录制数组或其他实现的指令源",
      output: "CommandFrame：时间戳、左右掌心位姿、可选骨盆高度和躯干前倾",
      detail: [
        "CommandFrame 的双手目标是世界系掌心 site 的位置与姿态，而不是关节角或力矩。CommandStream 定义 duration、update、reset、finished 接口，让上层不必关心来源。",
        "ArrayStream.update() 通过 searchsorted(..., side='right') - 1 选择已经到达的最新帧。50 Hz 指令每 20 ms 才换一帧，500 Hz 控制每 2 ms 运行，所以同一目标通常保持 10 拍。",
        "StartupApproach 在起步阶段只使用第 0 帧，从初始手位平滑接近目标，保持后再推进源时钟。默认整体偏移 2.6 秒，不会提前插值后续动作。",
        "当前数组实现会把索引裁剪到首帧，因此其时间边界保证依赖调用从首帧时间及以后开始；本项目生成的流从 0 开始，runner 也从 0 开始。"
      ],
      pitfall: "文件可以完整存在内存中；因果性约束的是控制链能读取的帧及其派生量。",
      readNext: ["pico", "reference", "runner"]
    },
    {
      id: "pico", title: "录制重定向：人体动作变成掌心目标", layer: "指令",
      path: "src/g1_wbc/command/pico.py", line: 87,
      summary: "从 15 骨骼 PICO JSON 中逐帧提取双手位姿、骨盆高度和躯干前倾。",
      input: "data/json/pico_stand.json 与机器人的初始锚点",
      output: "PicoJsonStream 输出的世界系 CommandFrame",
      detail: [
        "load_series() 读取时间、15 个骨骼的位置和 wxyz 四元数。PicoJsonStream 只用第 0 帧的双脚连线、root 高度、root 到肩中点方向标定 yaw、z_ref 和 pitch_ref。",
        "_frame() 把源腕点相对身体的位置做 yaw 对齐，并用机器人初始骨盆锚点放回目标世界系；之后根据手姿态加上腕点到掌心 site 的偏移。",
        "update(t) 用帧率和当前查询时间计算索引，再懒生成该帧目标。all_frames() 与 source_hand_body() 用于离线评估和对照，主循环不调用它们获取未来轨迹。"
      ],
      pitfall: "不要拿旧 data/retarget/pico_stand.npz 当成当前控制输入；当前链路直接使用 JSON。",
      readNext: ["streams", "reference", "metrics"]
    },
    {
      id: "reference", title: "参考生成：从跳变目标到连续状态", layer: "参考",
      path: "src/g1_wbc/control/reference.py", line: 121,
      summary: "递推手部位置、速度、加速度和姿态，并生成站立平衡参考。",
      input: "当前 CommandFrame、历史滤波状态、RobotState、dt",
      output: "左右 HandState 与 PostureState",
      detail: [
        "CausalHandReference 的位置更新是 a = ω²(target − p) − 2ωv，先算新速度，再用新速度推进位置。默认 ω=40 rad/s，加速度范数上限 30 m/s²；这不是读取轨迹的解析导数。",
        "旋转通过 SLERP 向当前目标靠近，用相邻两拍四元数误差求角速度，再差分求角加速度。HandState 同时提供 pos、vel、acc、quat、omega、alpha，供控制器构造加速度任务。",
        "HoldPosture 低通骨盆高度和躯干前倾；双手当前参考加速度的均值经过低通，形成 APA 质心偏置，再把 CoM 目标投到内缩支撑区域。它不预览未来手部运动。",
        "head_gate 随当前滤波后的前倾绝对值线性下降，默认在 15° 达到 0。这样前倾增大时会逐步降低锁定头部水平位置的任务权重。"
      ],
      pitfall: "目标、平滑参考、实际手位是三个不同信号；调带宽会改变参考的响应速度，不等于机器人一定能跟上。",
      readNext: ["controller", "wbc", "observation"]
    },
    {
      id: "observation", title: "状态估计：从关节和 IMU 认识机器人", layer: "状态",
      path: "src/g1_wbc/control/observation.py", line: 132,
      summary: "借助固定双脚假设，把可测传感器量变成浮基和全身状态。",
      input: "SensorSample：q、dq、IMU 四元数、陀螺、时间戳",
      output: "RobotState、估计手脚位姿、支撑多边形",
      detail: [
        "reset() 保存启动脚位锚点，并以模型标称站姿建立世界基准。update() 结合关节角做正运动学，用脚位相对锚点的误差修正骨盆位置。",
        "骨盆姿态由 IMU 和安装位置关系推算；骨盆线速度由位置差分加低通得到。IMU 若不刚性连接骨盆，角速度路径会使用姿态差分来处理关节相对运动。",
        "得到浮基与关节状态后，再通过模型计算 CoM、头、手和脚。脚位残差提供近似接触标志；没有足底力传感器，所以不能把这个标志当成真实接触力测量。",
        "仿真也先生成 SensorSample，再调用同一估计器。该设计用于保持仿真和真机的控制信息集一致。"
      ],
      pitfall: "脚滑动或离地会破坏固定双脚假设；模型反算不能凭空恢复真实滑移和足底力。",
      readNext: ["plant", "model", "controller"]
    },
    {
      id: "controller", title: "控制适配：调度求解与保持力矩", layer: "控制",
      path: "src/g1_wbc/control/controller.py", line: 55,
      summary: "把参考和估计状态交给 WholeBodyWBC，并处理求解间隔与失败回退。",
      input: "HandState、PostureState、RobotState",
      output: "29 维身体关节力矩 τ",
      detail: [
        "每到需要求解的 tick，先把估计 qpos、qvel、足接触标志和脚锚点注入 WBC 私有状态，再把双手参考打包传给 solve()。",
        "control_every=1 表示每拍求解；设为 2 时隔一拍求解，期间仍返回缓存的上一拍力矩。对于 500 Hz 物理循环，这对应约 250 Hz 的优化求解频率。",
        "若 solve() 返回 None，上层状态置为 failed，并从模型的 qfrc_bias 中取身体关节项作偏置补偿。它不是零力矩，也不是证明机器人此时仍能平衡。"
      ],
      pitfall: "Controller 抽象允许返回 None，但 WbcController 正常会返回当前或保持的力矩；不要把接口约定和具体实现混淆。",
      readNext: ["wbc", "plant", "runner"]
    },
    {
      id: "wbc", title: "全身 QP：在约束里共同完成任务", layer: "控制",
      path: "src/g1_wbc/control/wbc.py", line: 404,
      summary: "同时优化全身加速度、接触点力、关节力矩和接触松弛。",
      input: "估计状态、双手 6-DOF 参考、CoM 与姿态参考、模型参数",
      output: "τ(29)，另保留 q̈、接触力、松弛和求解状态用于诊断",
      detail: [
        "当前默认模型中，变量 x=[q̈(35), f(24), τ(29), slack(24)]，共 112 维。35 是 6 个浮动基座自由度加 29 个身体关节；8 个脚底接触点各有 3 维点力。",
        "硬约束包括浮基动力学、带松弛的接触加速度、摩擦锥近似、力矩与加速度界限、法向力和每脚 CoP 条件。软任务则用加权最小二乘表达手位、手姿态、CoM、骨盆、躯干、头和关节姿态目标。",
        "每拍更新 Jacobian、质量矩阵和偏置项，再更新预分配的 QP 系数。默认优先 Clarabel，返回无解时尝试 OSQP；仍无解则返回 None，交给 WbcController 回退。",
        "手部和全身任务共用同一个优化问题，所以伸手会带动腰腿一起调整。权重表示折中偏好，不意味着所有软任务都能同时精确满足。"
      ],
      pitfall: "文件顶部旧注释的 12 维接触力已不对应当前实现；以 n_contacts 与变量切片的实际构造为准。OSQP 兜底还依赖其求解器包可用。",
      readNext: ["model", "controller", "plant"]
    },
    {
      id: "plant", title: "仿真被控对象：力矩落到物理系统", layer: "执行",
      path: "src/g1_wbc/plant.py", line: 78,
      summary: "隔离传感器、动作执行和物理推进，落实仿真中的信息边界。",
      input: "WbcController 给出的 29 维 τ",
      output: "估计 RobotState，以及只供日志的仿真真值",
      detail: [
        "state() 不是直接返回 MuJoCo 的全量真值：先由 _sensor_sample() 读取关节和 IMU 对应量，再交给 FixedFootEstimator。hand_poses() 和 support_polygon() 也来自估计器。",
        "apply() 将所需力矩反解为模型位置执行器目标：ctrl = q + (τ + kv·q̇)/kp，再按关节范围裁剪。代码保留 WBC_TAU_DAMP 项，当前配置为 0，因此默认不额外扣除该阻尼。",
        "apply() 只写执行器；step() 才调用 mj_step。telemetry()['truth'] 单独保存骨盆、手脚、CoM 等真值，供 runner 记录和评估。",
        "手指执行器保持单独的 finger_ctrl，当前 WBC 的 29 维输出是身体关节力矩，不包含逐指抓握规划。"
      ],
      pitfall: "执行器目标裁剪和真实动力学会影响最终动作，QP 求出的 τ 并不等价于无条件精确施加。",
      readNext: ["observation", "deploy_plant", "metrics"]
    },
    {
      id: "model", title: "机器人模型：统一名称、索引和几何", layer: "状态",
      path: "src/g1_wbc/model.py", line: 83,
      summary: "加载 MuJoCo 模型，建立关节、执行器、手脚 site 和接触几何映射。",
      input: "模型 XML、标称站姿和增益配置",
      output: "RobotModel：索引集合、模型参数、站姿锚点和几何辅助方法",
      detail: [
        "_build_indices() 是理解数组下标的关键：body_qpos_adr 指向位置数组，body_dof_adr 指向速度自由度数组，body_act_ids 指向执行器。它们不能简单互换。",
        "ik_dof_cols 仅选择 6 个浮基自由度和 29 个身体关节用于 QP；完整 MuJoCo 模型还可能包含手指自由度。qpos 中浮基姿态用 4 维四元数，qvel 中角速度用 3 维，因此二者长度本来就不同。",
        "手和脚使用命名 site 作为控制点；脚踝下的球形 geom 用于提取接触点与支撑多边形。reset_to_stand() 保存 home_base、home_qpos 和初始手脚锚点。"
      ],
      pitfall: "不要把 nq、nv、n_ik 和 n_joints 当成同一个数，也不要把完整 qpos 的每一项都当成关节角。",
      readNext: ["observation", "wbc", "plant"]
    },
    {
      id: "pico_live", title: "实时遥操作：让手柄成为指令源", layer: "入口",
      path: "src/g1_wbc/pico_live.py", line: 253,
      summary: "接收 PICO TCP 快照，完成接管映射，再包装为 CommandStream。",
      input: "PICO TCP 手柄位姿、按键和本地接收时间",
      output: "TeleopStream；通过 --plant 选择仿真或 G1Plant",
      detail: [
        "PicoReceiver 在线程中接收数据；PicoTeleop 处理坐标基变换、位置比例、相对姿态以及接管锚点。A 键上升沿切换接管和释放。",
        "接管时记录手柄与机器人手部的对应锚点，以后按相对变化生成目标。数据超过 0.5 秒未更新时暂停目标更新，保持已有目标。",
        "TeleopStream.update(t) 把最新目标包装为 CommandFrame，时间戳写入当前控制查询时刻 t。它是无限时长流，finished 始终为 false。",
        "run_follow() 使用仿真 Plant；run_real() 才按需导入 deploy。--monitor 用于观察输入映射，不能把它和闭环跟踪模式混为一谈。"
      ],
      pitfall: "此流的 frame.t 是控制查询时间，不能用 t − frame.t 衡量网络延迟；网络新鲜度检查使用 recv_t。",
      readNext: ["streams", "deploy_plant", "hardware"]
    },
    {
      id: "deploy_plant", title: "真机适配：替换状态来源和执行端", layer: "部署",
      path: "src/g1_wbc/deploy/plant.py", line: 30,
      summary: "让 Unitree 低层接口实现同一个 Plant，并在输出侧接入安全监督。",
      input: "LowState 与模型顺序的 29 维关节力矩",
      output: "估计 RobotState 和按硬件顺序发送的 LowCmd",
      detail: [
        "reset() 连接接口并等待首个 LowState；state() 仅在 tick 变化时更新估计器。核心估计代码仍是 FixedFootEstimator，而不是从真机获得全身世界坐标真值。",
        "apply() 检查状态有效性和安全模式，把模型关节顺序转换为硬件顺序，再通过 SafetySupervisor.filter() 限幅。满足 ENGAGED 才发送请求力矩，否则发送零前馈力矩。",
        "LowCmd 设置 kp=0、dq=0，并保留 kd 阻尼项。step() 按控制周期等待；若已经超时，会重置墙钟基准，避免无限追赶欠下的周期。",
        "telemetry() 有温度、安全状态和估计接触信息，没有仿真 truth。真机周期默认与仿真不同，因此不要从同一个接口推断实时性能相同。"
      ],
      pitfall: "安全检查位于 apply() 输出端；当前 runner 不因 FAULT 自动停止 WBC 求解。零前馈 τ 也不等于含 kd 的电机总力矩为零。",
      readNext: ["hardware", "observation", "runner"]
    },
    {
      id: "hardware", title: "硬件边界：报文、关节映射与输出保护", layer: "部署",
      path: "src/g1_wbc/deploy/hardware.py", line: 258,
      summary: "封装 Unitree DDS 低层读写，并实现安全模式与力矩过滤。",
      input: "LowState、当前时间、力矩与关节边界",
      output: "LowCmd 与 IDLE / ENGAGED / FAULT / ESTOP 状态",
      detail: [
        "RobotInterface 定义 connect、latest、write、close。UnitreeG1Interface 把 SDK 报文转换为本项目的 LowState 和 LowCmd，使 G1Plant 不必处理每个 SDK 字段。",
        "SafetySupervisor.check() 检查无状态、LowState 超时和电机温度；异常写入 FAULT，ESTOP 拒绝继续通过。engage() 对 FAULT 或 ESTOP 返回 false。",
        "filter() 依次缩放并裁剪力矩、在关节软限位附近压掉继续向外的力矩、再限制相邻控制拍的力矩变化。关节角限位与力矩上限是两种不同单位的边界。",
        "部署测试使用 mock 接口核对映射和保护行为；这些测试不等于已经在真实机器人上完成闭环验证。"
      ],
      pitfall: "该安全层保护输出路径，不负责起立、自动接管或规划安全落脚；不能把接口实现等同于完整真机操作流程。",
      readNext: ["deploy_plant", "controller", "observation"]
    },
    {
      id: "metrics", title: "评估口径：三个误差分别在问什么", layer: "评估",
      path: "src/g1_wbc/eval/metrics.py", line: 155,
      summary: "从日志计算跟踪误差、平衡、平滑度、力矩利用率和估计误差。",
      input: "RunnerResult.log、机器人模型、动作区间",
      output: "compute() 返回的指标字典",
      detail: [
        "_arr() 优先取 *_true 仿真真值，缺失时回退到普通估计日志。因此控制器使用估计状态，并不意味着仿真评估也只用估计值；评估更接近真实物理结果。",
        "world 误差比较实际手位和指令在世界系下的位置。ref 误差比较实际手位和平滑参考。body 口径则把实际手位转到当前骨盆系，而指令减初始骨盆位置，包含身体倾斜带来的影响。",
        "compute() 默认排除起步区间，再计算双手合并 RMSE、头部峰峰值、支撑裕度、足端漂移、关节平滑度等。多个指标必须一起读，单独手部 RMSE 不能说明稳定性。",
        "仓库因果基线 world RMSE 约 40.3 mm、body RMSE 约 162.4 mm，两者口径不同。历史非因果 JSON 已标记 _invalid，不应和当前因果控制直接比较。"
      ],
      pitfall: "QP 失败为 0 不等于所有动作都安全；同一基线仍有足端漂移、力矩饱和和关节越限。",
      readNext: ["bench", "runner", "plant"]
    },
    {
      id: "scene", title: "关键帧场景：编写目标动作的另一条路", layer: "指令",
      path: "src/g1_wbc/scene.py", line: 48,
      summary: "把场景定义和目标轨迹采样成控制链可消费的指令流。",
      input: "definitions.py 的 Scenario 与 trajectory.py 的 BimanualTrajectory",
      output: "50 Hz ArrayStream，再经 StartupApproach 接入 runner",
      detail: [
        "Scene 初始化场景模型、BimanualTrajectory、支撑多边形和相机配置。它组织数据与模型，不包含 WBC 求解。PICO 录制分支直接走 PicoJsonStream。",
        "keyframe_stream() 按 50 Hz 采样轨迹的双手目标、骨盆高度和躯干前倾，用 ArrayBuilder 创建 ArrayStream。startup() 再加首帧过渡。",
        "trajectory.py 的插值属于目标编写阶段；实际控制每拍只能由 ArrayStream.update(t) 取得当前帧，速度和加速度参考仍由因果滤波递推。新增简单动作可先从 definitions.py 找到已有场景的结构。"
      ],
      pitfall: "关键帧文件可定义完整未来动作，但控制器不能绕过 stream 接口去读未来插值导数。",
      readNext: ["streams", "pipeline", "bench"]
    }
  ],
  glossary: [
    {term: "WBC / 全身控制", meaning: "把双手、腰腿、躯干和平衡放进同一控制问题，求各身体关节应施加的力矩。"},
    {term: "QP / 二次规划", meaning: "优化目标是二次函数，约束主要为线性等式、不等式和变量界限；本项目每次求解 112 维变量。"},
    {term: "因果性", meaning: "时刻 t 的动作只能由当前和历史信息决定；更改尚未到达的指令不应改变当前输出。"},
    {term: "CommandFrame / 指令帧", meaning: "上游希望机器人做到的双手位姿与可选全身目标，带时间戳；不直接等于电机命令。"},
    {term: "HandState / 手部参考", meaning: "经过因果递推的 pos、vel、acc、quat、omega、alpha，供 WBC 构造跟踪任务。"},
    {term: "Plant / 被控对象", meaning: "负责读状态、施加动作和推进时间的统一接口；具体实现可以是 MuJoCo 或真机。"},
    {term: "浮动基座", meaning: "机器人骨盆没有固定在世界上，除身体关节外还有平移和旋转共 6 个自由度。"},
    {term: "6-DOF 位姿", meaning: "三维位置加三维旋转。旋转在代码中常用 4 元数表示，并不因此多出一个旋转自由度。"},
    {term: "site / 控制点", meaning: "MuJoCo 模型中的命名坐标点；掌心 site 与人体录制腕点不是同一个位置。"},
    {term: "Jacobian / 雅可比", meaning: "把广义速度映射为手、脚或质心等任务点速度的矩阵；在加速度任务中也会出现其时间导数。"},
    {term: "CoM / 质心", meaning: "全身质量加权的位置；水平 CoM 目标是平衡任务的一部分。"},
    {term: "CoP / 压力中心", meaning: "足底接触力合成后对应的受力位置；QP 对每只脚的 CoP 区域施加约束。"},
    {term: "APA / 姿势调整", meaning: "这里用当前手部参考加速度形成质心偏置，补偿手臂运动影响；名称不代表代码在读取未来。"},
    {term: "SLERP", meaning: "四元数球面插值，用于平滑朝向；本项目控制层通常用 wxyz，部分外部接口用 xyzw。"},
    {term: "slack / 松弛变量", meaning: "允许某些约束存在有限残差，并在目标函数中惩罚残差，以缓解任务冲突。"},
    {term: "RMSE / 均方根误差", meaning: "把误差平方后求平均再开方；必须同时说明坐标系、比较目标和统计时间区间。"},
    {term: "控制频率与实时因子", meaning: "500 Hz 描述仿真逻辑周期；实时因子=模拟时长/墙钟耗时，低于 1 表示计算赶不上真实时间。"},
    {term: "前馈力矩 τ 与伺服 ctrl", meaning: "WBC 输出身体关节力矩；仿真 Plant 会将其转换为位置执行器目标，真机 LowCmd 则还含 kp、kd 等项。"}
  ],
  quiz: [
    {question: "本项目主控制链的学习或优化过程是什么？", options: ["反复训练策略网络", "每拍求解全身动力学 QP", "从 RL 日志直接复制动作"], answer: 1, explanation: "当前核心是因果参考与 WBC；eval/rl_compare.py 只负责读取已有 RL 日志进行指标对照。"},
    {question: "默认 50 Hz 指令与 500 Hz 控制下，两帧指令之间通常发生什么？", options: ["读取下一帧并提前插值", "控制器完全停住", "保持当前目标，参考滤波每拍继续递推"], answer: 2, explanation: "一帧指令约保持 10 个控制拍。递推参考只用当前目标和历史滤波状态，不需要未来指令。"},
    {question: "仿真里的 WbcController 实际读取哪种状态？", options: ["关节与 IMU 经 FixedFootEstimator 得到的估计状态", "直接读取骨盆、CoM 和足底力真值", "只读取目标动作，不读取机器人状态"], answer: 0, explanation: "MujocoPlant 同样先生成 SensorSample。仿真真值单独进入 telemetry 和 *_true 日志，供评估使用。"},
    {question: "默认模型的 QP 变量总维数是多少？", options: ["29", "88", "112"], answer: 2, explanation: "35 维全身加速度 + 24 维接触点力 + 29 维关节力矩 + 24 维接触松弛 = 112。"},
    {question: "WBC 无解且兜底也返回 None 时，WbcController 如何处理？", options: ["发零力矩并停止整个主循环", "返回模型身体关节的偏置补偿，并标记 failed", "加载下一帧未来动作重新规划"], answer: 1, explanation: "controller.py 使用 qfrc_bias 的关节项回退。真机输出侧的 SafetySupervisor 是另一层机制，不能与求解失败回退混为一谈。"},
    {question: "tests/test_causality.py 的未来分叉实验直接验证了什么？", options: ["真实硬件在所有场景都不会摔倒", "完整 WBC 在所有参数下都有可行解", "使用 _ZeroController 的主循环在相同前缀下日志一致"], answer: 2, explanation: "该测试还检查指令不返回未来帧、起步只用首帧，但 _run() 使用 _ZeroController；不能把覆盖范围扩大为完整 WBC 或真机性能证明。"}
  ]
};
