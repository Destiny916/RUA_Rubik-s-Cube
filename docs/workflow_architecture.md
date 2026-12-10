# RUA Rubik's Cube 工作流架构

**目标平台：** AgiBot G2 + Ominipicker，轮式底盘双臂上身

**工作场景：** 机器人停靠在桌子前，魔方位于桌面可达区域

**目标实现仓库：** `https://github.com/Destiny916/RUA_Rubik-s-Cube.git`

**状态：** 实施中。魔方状态合法性检查、随机打乱和确定性解法回放已实现，G2 双臂仿真和视觉技能正在开发。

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
2. `cube_vision.py` 当前检测贴纸颜色组件、聚类 RGB-D 点并估计桌面系可见贴纸簇追踪点。追踪器用该点速度和 RGB 外观变化做静止判定。追踪点不等于几何中心，完整姿态/角速度与九格 facelet 解码仍待实现。
3. 补偿腕部相机运动。应使用机器人关节反馈和相机外参，把相机运动造成的图像位移与魔方在桌面上的实际运动区分开。
4. 生成 `CubeTargetReport`，至少包含目标 ID、世界系位姿、线速度、角速度、检测置信度、观测时间戳和图像引用。
5. 静止许可要求目标置信度满足阈值，平移速度、角速度和位姿变化在连续新帧及规定观察时长内低于配置阈值。重复同一帧不增加稳定计数。
6. 目标丢失、速度超限、位姿跳变或落在工作空间外时，清除稳定计数并返回跟踪。静止许可重新成立后，才可进入预抓取与抓取。

运动停止门限、持续时间、有效帧数和位姿方差需要根据目标相机、模拟帧率、噪声与魔方尺寸标定。上述参数是场景配置，不由 LLM 根据文字临时生成。

相机安装位置仍需通过 G2 的视野和可达性验证。宽视场 RGB/RGB-D 相机可负责整张桌面的目标发现，腕部 RGB-D 可负责近距离定位和预抓取校准。若只使用腕部相机，必须建立可覆盖整个随机放置区域的观察姿势，并在相机运动补偿后做静止判定。

## 魔方逻辑状态和物理目标信息

魔方的物理目标位姿与 54 格贴纸状态分开表示。

- **物理目标信息是必需的**，包含魔方在桌面坐标系的位置、朝向、速度和跟踪置信度。无论用户是否提供魔方颜色状态，机器人都必须通过视觉确认抓取位置和静止状态。
- **魔方贴纸状态是可选输入**。用户可直接提供合法的标准 3×3 `54 facelets` 状态，解析器校验后跳过相机读取贴纸的步骤。
- 若求解任务没有外部状态，LLM 可请求 `inspect_cube_state`。视觉模块识别可见面、格点、颜色、朝向及置信度，状态解析器检查六色计数、角块/棱块朝向与置换合法性。
- `rubik_partial.py` 对方向规范化后的五面输入枚举未知面的贴纸，并通过完整 cubie 合法性校验。只在产生唯一合法 `54 facelets` 时接受。若为零解、多解或识别置信度不足，调度器应补读第六面或重拍，LLM 不依据自然语言补猜颜色。当前相机图像尚未接入该颜色/格点解析器。

图像可以和结构化观察结果一起提供给 LLM。目标检测、位姿估计、静止许可和魔方状态合法性都必须有可验证的程序化结果，不能只依赖图像文本描述。

## LLM 与 RUA 的请求和结果循环

`rua_planner.py` 通过 OpenAI-compatible endpoint 调用默认模型 `gpt-6.2-sol`，逐轮选择一个注册语义技能。每轮由运行时传入当前阶段允许的技能和结构化 observation，规划器校验技能参数及 solver 给出的下一步面转。RUA 运行时仍需实现相机读取、状态报告、实际技能参数校验、低层策略/控制器调用、执行反馈和失败暂停。LLM 不直接生成关节角或高速控制量。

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
