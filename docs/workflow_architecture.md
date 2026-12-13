# RUA Rubik's Cube 工作流架构

**目标平台：** AgiBot G2 + Ominipicker，轮式底盘双臂上身

**工作场景：** 机器人停靠在桌子前，魔方位于桌面可达区域

**目标实现仓库：** `https://github.com/Destiny916/RUA_Rubik-s-Cube.git`

**当前状态**。Windows 与 WSL 均已接通 G2 MuJoCo 的腕部 RGB-D、追踪、抓取、五面推理和单技能调度。静止 seed 41 的 RUA 流程通过首步 U，并会尝试后续 D2 准备、工位对齐和接触执行。WSL 在新 RGB-D 核对工位后通过四段右臂过渡，但 D 面首次接近因桌面接触或碰撞门控失败，未执行 D quarter，求解队列保留 D2 并进入恢复。Windows 当前尝试在 D 工位对齐的持件路径检查失败。独立准备工位上的 D2 已在 WSL 完成两次接触转动与逐次 RGB-D 验证。动态 seed 123 仍停在 B2 技能前。复现命令与试验边界见 [仿真验证记录](simulation_setup.md)。

## 已验证能力与当前边界

- 当前 decoder 在 `cube_facelets_vision.py`，接收调用方同步的左、右腕部 RGB-D 视图，每次最多两路，并输出方向规范化的部分 URFDLB facelets。它要求面中心候选唯一且两两一致，中心位置须在 `cube_size / 6` 内；并列歧义安全返回 `needs_reorient`。实现提交为 `a1428c8baf8b58242f9e237445c6eedf98085391`，测试覆盖稀疏可见面有 5 个贴纸命中时仍可拟合。
- decoder 已在固定 G2 模型的仿真腕部相机渲染上作探索性检查。seed 1、3、41 有效输出 17、25、26 个已知格，与场景真值无 oracle mismatch；seed 0、8 因面中心共识歧义返回 `needs_reorient`。这不是实体硬件测试。
- WSL 使用固定 wrist-camera mounts 对 AgiBot G2 仿真模型的空中固定中心位置渲染全部 24 种离散朝向。10/24 输出 partial facelets，其并集覆盖 53/54 格且无重叠分歧，包含五个完整面及 L 面 8/9 格。离线将不完整的 L 面设为未知后，`infer_missing_face` 返回唯一状态并精确匹配场景 scramble；`solve_facelets` 返回 22 步并回放至 solved。该过程没有机器人运动或抓取，也没有接入 runtime accumulation。
- `rua_runtime.py` 已把 canonical RGB-D decoder result 的跨观察 facelet 累积、冲突拒绝、唯一五面补全、确定性求解、单步技能规划与 mock executor 反馈接在一起。每步只执行一个注册技能。旋转调用必须匹配 solver 队列首步，executor 必须返回 `move_applied`、同一 move 和 post-turn facelet observation。runtime 按预期 move 从当前完整状态预测下一状态，并逐格比对新观测中所有已知格，同时要求至少观测到一个预测颜色有变化的位置，避免沿用转动前的未变化单格证据。缺观测、无变化位置证据、歧义或任一格不符都会进入只允许 `stop_and_reobserve` 的恢复阶段。验证通过后以新 observation 替换旧累积状态，再推进一步。成功重观测会清除旧状态并用新观测重新求解。runtime 使用脚本化 planner/mock executor 自动测试，不连接相机、GPT endpoint、机器人关节或物理接触。
- Runtime 从 `TRACK_CUBE_UNTIL_STABLE` 开始，只在目标报告具有非空 target ID、有效世界位姿/近似单位四元数、新鲜 observation ref、阈值内置信度与速度及足够稳定时长后进入 `GRASP_AND_STABILIZE_CUBE`。目标 observation ref 不允许重放。持有期间提供的 target report 也必须匹配原目标并通过位姿、四元数、置信度、速度、稳定时长和新鲜度校验。执行器提供的 held 状态或目标 ID 一旦与已验证状态矛盾，runtime 立即进入恢复，当前 face turn 不推进。执行器确认 `cube_held_stable`、`held=true` 且 target ID 匹配后才允许 inspect、reorient、rotate 或 release。抓取/释放状态在 mock 流程内做强制校验，不能据此宣称硬件抓取可用。
- 面片 observation ref 必须存在且在整个 task 中不重复，重抓不会清除已使用 ref。重抓后重用抓取前图像会被拒绝。Rotate executor 显式报告 `needs_regrasp` 时，mock runtime 可只开放 `regrasp` 或 `stop_and_reobserve`。Regrasp 必须确认仍持有相同 target ID，成功后清除旧 facelet/solver state 并强制重新读面、重新求解。普通 turn 失败仍只允许 stop-and-reobserve。
- `RuntimeStep` 带 task ID、单调 sequence ID、observation ref 和 runtime wall-clock duration。executor 的 target report/held 状态/观测引用会自动进入后续 planner observation。释放需验证 held=false、target ID 匹配且 facelet state solved；finish 需已释放、solved 且执行器回报不与已释放状态矛盾。全部使用 scripted planner/mock executor，不连接实体 G2。
- `cube_kinematics.py` 使用 canonical facelet 状态验证单步面转、逆转、半转和 solver 回放。它是逻辑/运动学状态层，不能替代当前 MuJoCo 单刚体场景中的物理分层转动。
- `cube_pose.py` 保留 26 个可见 cubie 的 solved 坐标身份，在整数格点上更新选中层位置和局部贴纸法向量。它不提供 facelet 转换或物理接触模型。
- `scripts/layered_cube_mjcf.py` 是隔离的 MuJoCo 层转和相机 fixture。26 个 cubie 使用 freejoint，非选中层由 world-anchor weld 固定，选中 9 个 cubie 转接到对应 hinge carrier 并用 position servo 转动。完成后按当前世界位姿更新 weld 并恢复锚定。fixture 的 `render_rgbd()` 返回真正渲染的 RGB/depth、fovy 和相机位姿，可直接交给 `RGBDFaceletDecoder`。R 面转动后的斜视相机 partial result 中 27 个已知格均与预测逻辑状态匹配；overhead 单面视角安全返回 `needs_reorient`。状态面片 oracle 从 MuJoCo body pose 另行读取，不注入 decoder。Fixture 假设非选中 cubie 已由世界锚定，不包含双臂抓持、接触力学或 G2 场景连接。伺服未到位时尝试回滚，后置检查/读帧异常会要求 reset。
- `run_g2_layered_tabletop.py` 在同一 MuJoCo 运行中执行跟踪、抓取、交接及指定试验。静止 seed 41 在持件补拍并核对回位后读到 45 格，唯一补全 R 面，确定性求解器输出 22 步。运动后停止 seed 123 的持件读面覆盖 33 格，返回 `need_more_faces`。
- `--turn-u` 已在两种参考场景验证双臂接触驱动的 U。静止 seed 41 还通过了 `--initial-facelets` 的来参状态核对和转后放置。装载场景时可指定任一面为被动转层，双臂执行轨迹目前验证到 U。
- 静止 seed 41 的 `--turn-u2 --place-after-turn` 在同一仿真状态连续执行两个 U。右手松爪退回观察位，第二次依照新腕部 RGB-D 重算接近姿态。两次转后均通过视觉复核，随后放回桌面。夹持恢复和切换到其他面的连续解法仍待验证。
- `--turn-from-vision` 在静止 seed 41 从腕部读数生成解法并执行首步 U，两端通过转后核验与可选的放置。`scripts.run_g2_rua_runtime` 在动态 seed 123 合并时序与持件读数到 52 格，完整读取五面并唯一补全 L 面。
- 当前机器尚未接入实体 G2 控制器及腕部深度流，也未配置 `LLM_BASE_URL` 或 `LLM_API_KEY`。EVA 模拟传输回环与脚本化技能调度已有自动测试。

下文的请求、结果循环与技能清单描述目标架构。`scripts.run_g2_rua_runtime` 已绑定 MuJoCo 执行器，在线 GPT-6.2-sol 已调度到首步 U 验证及 D2 尝试，完整跨面求解和实体 G2 接入待验。

## 场景和启动模式

先将 G2 轮式底盘停靠在桌前，魔方落在桌面规定的可达区域内。第一阶段不需要底盘导航。仿真场景使用固定的桌面、机器人停靠位置、照明和相机标定，避免场景随机变化掩盖感知与操作错误。

测试时支持两种魔方初始状态。

| 模式 | 初始条件 | 抓取前要求 |
| --- | --- | --- |
| `stationary_random` | 每个回合把魔方随机放在桌面的可达区域，放好后保持静止 | 视觉检测魔方并持续确认目标位姿稳定 |
| `motion_then_stop` | 魔方在桌面有界区域内经历随机平移和旋转，随后停止 | 连续跟踪位置与朝向，确认平移和旋转都稳定后才允许抓取 |

仿真需限制随机轨迹在桌面边界、机械臂可达空间和夹爪安全距离内。随机种子、起始位姿、运动轨迹与停止时刻应进入回合日志，以便复现误检和失败轨迹。

## 视觉跟踪和静止许可

`reBot_RS_Camera-Follow` 可以作为腕部相机跟踪与视觉伺服的设计参考。其公开说明和代码处理 B601-RS 的手掌识别、腕部 RGB-D 深度采样、三维投影、目标滤波、运动学视觉伺服、夹爪映射和桌面保护。目标输入是手部关键点，项目没有魔方检测器。代码里的静止速度保持处理机器人输出的残余运动，不能替代魔方的桌面静止判定。

按相同的职责边界为魔方实现跟踪管线。

1. 从已标定的 G2 相机流获取 RGB，具备深度时同步读取 RGB-D。
2. `cube_vision.py` 检测颜色贴纸簇并跟踪可见表面参考点。`cube_facelets_vision.py` 从同步 RGB-D 点云拟合可见面和 3×3 网格，用唯一且两两一致的中心候选确定 face ID，再把格子方向规范化到 URFDLB。并列中心候选返回 `needs_reorient`。实体相机色彩/深度标定和完整角速度估计仍待实现。
3. 补偿腕部相机运动。应使用机器人关节反馈和相机外参，把相机运动造成的图像位移与魔方在桌面上的实际运动区分开。
4. 仿真的 `RGBDCubePoseTracker` 用标定双腕 RGB-D 估计世界系位姿，以相邻帧的位姿差估计线速度和角速度，并记录目标 ID、置信度、时间戳和图像引用。
5. 静止许可检查置信度、线速度、角速度和连续新帧的稳定时长。重复帧不计入稳定时长。
6. 目标丢失、速度超限、位姿跳变或落在工作空间外时，清除稳定计数并返回跟踪。静止许可重新成立后，才可进入预抓取与抓取。

运动停止门限、持续时间、有效帧数和位姿方差需要根据目标相机、模拟帧率、噪声与魔方尺寸标定。上述参数是场景配置，不由 LLM 根据文字临时生成。

相机安装位置仍需通过 G2 的视野和可达性验证。宽视场 RGB/RGB-D 相机可负责整张桌面的目标发现，腕部 RGB-D 可负责近距离定位和预抓取校准。若只使用腕部相机，必须建立可覆盖整个随机放置区域的观察姿势，并在相机运动补偿后做静止判定。

## 魔方逻辑状态和物理目标信息

魔方的物理目标位姿与 54 格贴纸状态分开表示。

- **物理目标信息是必需的**，包含魔方在桌面坐标系的位置、朝向、速度和跟踪置信度。无论用户是否提供魔方颜色状态，机器人都必须通过视觉确认抓取位置和静止状态。
- **魔方贴纸状态是可选输入**。调用方可以用 `CubeTaskRuntime(initial_facelets=...)` 提供标准 3×3 的 54 格 URFDLB 状态。初始化时校验合法性并求解，确认抓到同一静止目标后才使用该状态。每个转面仍需用新 RGB-D 面片验证。恢复或重抓之后重新读面。
- 求解任务没有外部状态时，调度器可请求 `inspect_cube_state`。`cube_facelets_vision.py` 输出 canonical partial facelet 串。`rua_runtime.py` 按 canonical facelet index 合并读数，五面完整时调用 `rubik_partial.py`，只接受与第六面已有读数一致的唯一合法补全。
- 视觉结果为 `needs_reorient`、完整面不足五个或五面补全无唯一解时，G2 仿真入口提供 `inspect_missing_faces`。该技能在左手持续支撑下改变整体观察姿态，读取新双腕 RGB-D 并返回原工作姿态，回位检查通过后才提交 canonical 面片。runtime 合并读数并重新检验唯一合法补全。通用 runtime 默认仍提供带离散角参数的 `reorient_cube`，接入 G2 时显式启用补拍技能。

图像可以和结构化观察结果一起提供给 LLM。目标检测、位姿估计、静止许可和魔方状态合法性都必须有可验证的程序化结果，不能只依赖图像文本描述。

## LLM 与 RUA 的请求和结果循环

`rua_planner.py` 提供使用 OpenAI-compatible endpoint 和默认模型 `gpt-6.2-sol` 的受限 planner。当前主机已配置用户环境变量并在普通 MuJoCo 入口完成在线单技能调用。提示词包含当前可用技能的参数 JSON schema。`rua_runtime.py` 每步传入当前阶段允许技能和结构化 observation，并将 solver 首步作为 `expected_cube_move`。对 rotate_face 结果，还要核对执行 postcondition、完成的准确 move 和 RGB-D partial facelet 观察与预测逻辑状态一致，才推进求解队列。相机采集与变换、稳定目标和抓取前置检查、真实 RUA skill executor、低层策略/控制器调用、物理状态回读仍待接入。LLM 不直接生成关节角或高速控制量。

```text
用户任务与场景模式
        ↓
LLM 输出 observe_scene 请求
        ↓
RUA 读取图像，跟踪魔方，确认静止，按需读取魔方状态
        ↓
RUA 返回图像引用、目标位姿/静止报告和可选魔方状态
        ↓
LLM 依据报告输出一个经过校验的技能指令
        ↓
RUA 执行一个技能并返回执行结果与新观察
        ↓
LLM 选择下一项技能、恢复、重新观察或结束
```

建议的执行状态如下。

```text
TASK_RECEIVED
  → OBSERVE_SCENE
  → TRACK_CUBE
  → WAIT_FOR_STOP
  → TARGET_STABLE
  → CUBE_STATE_READY（用户输入或可选观测）
  → SKILL_REQUESTED
  → SKILL_EXECUTING
  → VERIFY_RESULT
  → SKILL_REQUESTED（仍有操作）
  → RELEASE
  → COMPLETE
```

跟踪丢失或魔方重新运动时回到 `TRACK_CUBE`。魔方状态无效时回到 `CUBE_STATE_READY` 前的观测阶段。抓取滑脱或执行结果与预期不一致时进入恢复状态，重新观察物理位姿和魔方逻辑状态后再决定后续动作。

每条 RUA 结果至少包括 `task_id`、`sequence_id`、技能名、状态、目标/魔方状态摘要、执行耗时、故障代码和最新观察引用。每项操作完成后，由 RUA 返回报告，LLM 再决定后续技能。

## 技能清单

| 技能 | 作用 | 主要输入 | 成功反馈 |
| --- | --- | --- | --- |
| `track_cube_until_stable` | 在桌面上发现并连续跟踪魔方，静止许可成立后锁定目标 | 场景模式、图像流、工作空间 | 稳定位姿、速度、置信度和稳定时间 |
| `inspect_cube_state` | 读取可见贴纸并计算状态，或按需执行多视角观察 | 目标 ID、相机图像、面朝向约定 | 54 格状态、置信度、合法性结果或需补拍的面 |
| `inspect_missing_faces` | 根据缺失格补拍，验证持件并恢复原工作姿态 | 空参数，轨迹由技能内部规划 | 新 canonical 面片、唯一观察引用和回位位姿 |
| `grasp_and_stabilize_cube` | 根据视觉定位接近、夹紧并固定魔方 | 稳定目标位姿、抓取姿态约束 | 夹爪状态、保持稳定性、估计魔方位姿 |
| `reorient_cube` | 旋转整颗魔方以调整观察或操作朝向 | 目标整体朝向或离散旋转角 | 新整体朝向及验证观察 |
| `rotate_face` | 相对其他层转动一个指定面，用于执行求解器面转步骤 | U/R/F/D/L/B、方向、90°/180° | 实际面转、更新后状态及成功/失败结果 |
| `restore_cube_pose` | 将魔方送回约定桌面工作位或抓取位 | 目标工作位姿 | 位置和朝向误差、稳定结果 |
| `place_and_release_cube` | 将魔方安全放置并张开夹爪 | 放置位姿 | 释放状态和放置后的目标位姿 |
| `stop_and_reobserve` | 暂停后续计划并重新取得视觉/逻辑状态 | 失败类别或状态不一致原因 | 最新观察和可恢复状态 |

`reorient_cube` 改变整颗魔方在空间中的朝向。`rotate_face` 改变魔方的层状态。解魔方需要 `rotate_face`，观察面和重新定位可使用 `reorient_cube`。`rotate_face` 使用标准 URFDLB 记法，正 `quarter_turns` 表示从目标面的外侧观察顺时针转动，solver 带撇号的动作使用负数。实际运动方向由执行器按魔方当前姿态映射到世界坐标。

## LLM 任务输出合同

初始任务可以包含目标、场景模式和可选的魔方状态。

```json
{
  "task_id": "solve-001",
  "goal": "solve_cube",
  "scenario_mode": "motion_then_stop",
  "cube_state": null
}
```

RUA 的目标状态报告示意如下。

```json
{
  "task_id": "solve-001",
  "status": "stable",
  "target_pose_world": {
    "position": [0.42, 0.08, 0.76],
    "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]
  },
  "linear_speed_m_s": 0.002,
  "angular_speed_rad_s": 0.01,
  "confidence": 0.97,
  "stable_duration_s": 0.8,
  "cube_state": null,
  "observation_ref": "frame-sequence-or-file-key"
}
```

接到结构化报告后，LLM 输出单个技能指令。当前 Python planner 对注册技能、阶段白名单、参数范围和 solver 下一步做程序化校验。RUA executor 接入后仍须按机器人状态、执行前置条件和安全 limits 再次校验，再调用低层策略。

```json
{
  "task_id": "solve-001",
  "sequence_id": 1,
  "skill": "grasp_and_stabilize_cube",
  "parameters": {
    "target_id": "cube-1",
    "pose_ref": "latest_stable_target"
  },
  "expected_postcondition": "cube_held_stable"
}
```

## 测试模式和指标

每种场景模式都使用相同的 RUA 接口，场景生成器单独管理随机位置、运动轨迹和停止时刻。相机颜色读取只在经过标定的正常照明下评测。

- 在多个桌面位置、魔方初始朝向和运动轨迹下测量检测率、位姿误差和目标关联丢失率。
- 测量运动中误触发静止许可的比例、停止后达到许可的时延，以及静止窗口内最大位姿漂移。
- 统计抓取成功率、夹持后滑移、整颗魔方重定向误差、每个 `rotate_face` 的精确成功率和放置成功率。
- 对预先给定的合法魔方状态回放确定性解法，统计单面转误差恢复率和端到端解出率。
- 注入深度无效、跟踪丢失、魔方再次移动、抓取失败、面转失败、RUA 超时和状态回报不一致。

开始闭环求解前，应先让两种初始模式分别通过目标跟踪、停止判定、抓取与放置门槛。之后再加入状态读取、整颗魔方重定向和求解面转。

## 当前待定参数

- G2 仿真模型导入和移动底盘停靠姿态。
- 宽视场跟踪相机与腕部近距相机的分工，及是否使用 RGB-D。
- 魔方运动范围、运动时长、停止判定阈值、稳定观察时长和检测置信阈值。
- `grasp_and_stabilize_cube`、`reorient_cube`、`rotate_face` 和 `place_and_release_cube` 对应的训练策略及观测/动作合同。
- 目标训练模型或 checkpoint 尚需定位并核验。
- 预先提供魔方状态的 schema，以及按需面读取时的状态合法性接口。
- 左右腕相机标定值、可用训练策略及其输入/动作合同、RUA 仿真 adapter 和完整视觉到面转闭环。

## 参考来源

- [AgiBot G2 URDF 与双腕 camera link](https://github.com/Noietch/EVA-CLIENT/blob/main/src/robots/zoo/agibot_g2/assets/g2_description/urdf/G2_rokae_ominipicker.urdf)
- [AgiBot G2 实机相机 adapter](https://github.com/Noietch/EVA-CLIENT/tree/main/examples/hardware/agibot_g2)
- [reBot RS Camera Follow](https://github.com/Yang-Ci/reBot_RS_Camera-Follow)
- [reBot 手掌与深度管线](https://github.com/Yang-Ci/reBot_RS_Camera-Follow/blob/main/robot_follow/perception/pipeline.py)
- [RUA Rubik's Cube 目标仓库](https://github.com/Destiny916/RUA_Rubik-s-Cube)
