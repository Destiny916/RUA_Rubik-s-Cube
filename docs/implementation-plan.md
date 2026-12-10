# RUA 双臂魔方任务：平台选型和缺项实施计划

**日期：** 2026-12-10

**状态：** 调研与执行计划，尚未开始魔方场景实现

**目标：** 使用双臂机器人观察、求解并闭环拧好标准 3×3 魔方。优先采用轮式或其它移动底盘双臂平台，仿真器按模型和策略接口决定。

## 结论

LLM 负责将操作任务拆到阶段/技能层，并根据每个动作后的视觉和执行结果决定继续、重拍、重新定位或恢复。结构化视觉模块给出颜色和目标位姿，合法性解析器检查魔方状态，低层策略执行高频运动闭环。

五面补全对有效、朝向已知的标准 3×3 状态可以用角块和棱块合法性约束确定。要将识别结果固定到统一的 U/R/F/D/L/B 方向，校验每种颜色九格、角/棱块方向和置换约束；状态多解、低置信或不合法时应重拍并读第六面。

本地 `LLM_VLA` 是两关节 Franka 演示，不具备双臂 RUA、腕部相机流、魔方状态求解或目标策略。工作区也没有该任务用的 checkpoint。方案必须先落实机器人模型、动作技能和观测合同。

目前优先评估轮式底盘双臂机器人 AgiBot G2 + Ominipicker。该仓库已有双手 RGB observation adapter，固定底盘即可先验证桌面抓持和转面。若仿真资产/策略不匹配，可用通用移动底盘加双臂夹爪或 `dual_yam` 作为替代。只有确实需要双足外观或行走时再增加 G1 的平衡和运动工作。

场景统一为 G2 停靠在桌前，魔方位于桌面可达区域。测试“随机位置放置后静止”和“随机运动一段时间后停止”两种模式。两种模式都先通过视觉跟踪确认目标位姿，动态模式还要等待平移与朝向同时稳定。逻辑魔方状态可由任务输入直接提供，也可由机器人按需读取。详细的 LLM/RUA 往返、目标报告和技能接口见[工作流架构](workflow_architecture.md)。

## 公开模型筛选

| 候选 | 已核实结构 | 传感器实况 | 用途与缺口 |
| --- | --- | --- | --- |
| **[AgiBot G2 Ominipicker URDF](https://github.com/Noietch/EVA-CLIENT/blob/main/src/robots/zoo/agibot_g2/assets/g2_description/urdf/G2_rokae_ominipicker.urdf)** | 轮式底盘、人形上身，双 RoKAE 7DoF 臂、Ominipicker 夹爪、左右腕 camera 固定 link | URDF 无 sensor/plugin。EVA 实机 adapter 有左右手 RGB feed 和 `cam_left_wrist` / `cam_right_wrist` 字段 | **当前优先候选。** 固定移动底盘即可先验证桌面双臂拧面。仿真仍需添加 RGB sensor，若策略需要深度，再添加 RGB-D。真实 node 需专有 GDK |
| 通用移动底盘 + 双臂夹爪 | 按场景选轮式底盘和两支机械臂 | 可配置模拟器 RGB/RGB-D 和 camera topics | 灵活、不依赖厂商人形形态，但需自己拼接 URDF、底盘稳定性、相机和运动接口 |
| [Unitree G1 DEX1-1 官方 URDF](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf) | 29 DoF 双足人形，双臂，DEX1-1 双指手。XML 可解析，42 links、41 joints | 没有相机 link/sensor | 可选双足对照。需要增加腕相机，锁定站姿并验证平衡/接触。用户目前并不要求双足 |
| [EVA-CLIENT dual YAM](https://github.com/Noietch/EVA-CLIENT/blob/main/src/robots/zoo/dual_yam/assets/yam.urdf) | 双臂和双指夹爪、腕 camera 壳体 | 只有 `wrist_camera` visual mesh，未见 sensor、话题或 camera plugin | 适合在现有 dual_yam sim evaluation 路线上试转面原语。不能只靠现有 URDF 做视觉闭环 |
| [Franka D405 + Robotiq 2F-85 Xacro](https://github.com/frankarobotics/franka_ros2/blob/jazzy/franka_description_extensions/franka_vision_and_manipulation_kit/accessories/robotiq_gripper_with_realsense_camera.xacro) | Robotiq 2F-85、腕相机安装座、D405 xacro | 包含 RealSense 传感器描述；传感器 driver/仿真 plugin 需按运行端另外启动 | 可借用相机 mount、sensor optical frame 和 gripper 组合方式。单臂 Franka 配件，不是人形整机 |
| [ROSClaw G1 e-URDF zoo](https://github.com/ros-claw/rosclaw/tree/main/e-urdf-zoo/g1) | 附带 G1 MJCF、e-URDF 和占位 `robot.urdf` | 没有腕部 RGB/RGB-D | 占位 URDF 明确说明实际运动学在 MJCF/e-URDF，不作为直接导入目标；可参考模型注册和 MuJoCo 支持 |

GitHub 上 [Unitree 官方 G1 描述说明](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/README.md)列出 `g1_29dof_mode_15_with_dex1_1` 为带 DEX1-1 双手的 G1 变体。仓库根许可证被 GitHub API 报告为 BSD-3-Clause。确认供应商 mesh 文件的再分发条件后再复制或提交资产。

GitHub [EVA-CLIENT](https://github.com/Noietch/EVA-CLIENT/tree/main/examples/hardware/agibot_g2) 的 AgiBot G2 README 记录真实手部 RGB 摄像头和无需 GDK 的 fake node。该机器人仓库根许可为 Apache-2.0。实机驱动说明不等于现成 Gazebo/Isaac/MuJoCo 相机插件。

**建议的选型路径**

1. 优先验证 G2 Ominipicker URDF、左右腕 RGB adapter 和策略输入能否对接。若成立，先固定底盘做桌面魔方操作，不接导航/移动任务。
2. 若 G2 仿真 sensor 或策略资产不足，比较通用移动底盘 + 双臂夹爪与 `dual_yam` 操作基线。
3. 只有未来需要双足展示或行走能力时，再引入 Unitree G1 + DEX1-1，并增加站立控制和平衡评测。
4. 对同一传感器/策略接口做可重复样例后，再决定 MuJoCo、Gazebo、Webots、PyBullet 或 Isaac Sim/Lab。不要因为本机安装了 Isaac Sim，就锁定最终场景。

## 当前缺项

| 子系统 | 已有依据 | 需要建设或核对的项目 |
| --- | --- | --- |
| RUA | 论文笔记给出了 LLM/规划器调用冻结策略的先例 | 定位用户具体 RUA 源码/接口，锁定 Git commit、动作 skill schema、observe/act 频率、失败信号和终止约定 |
| 机器人模型 | 公开 G1、G2、dual_yam URDF 候选 | 末端可达性、工位布局、手指接触面、夹持力、URDF mesh 闭合、固定底座/稳定站姿和碰撞性能 |
| 相机 | G2 有实机 RGB key，Franka xacro 有 D405 mount/sensor 参考 | 两侧腕部 transform、optical frame、分辨率/FOV、depth range/噪声、渲染插件、图像标定、模拟/策略输入分辨率匹配 |
| 魔方资产 | 尚无 3×3 CAD/物理模型 | 九个中心/角/棱面贴纸颜色；分层旋转 joint/关节；惯性、摩擦、面片间隙、旋转限位和真实接触效果 |
| 视觉状态 | 尚无项目内图像感知 | 六面 grid/corner/edge cell segmentation、颜色标定、置信区间、遮挡检测、面 ID/方向跟踪和 reobserve |
| 五面补全 | 有算法描述但未实现 | 转成 corner/edge cubie state，枚举未知第六面，检查颜色数、角扭转总和、棱翻转总和、角棱置换奇偶和唯一解 |
| 解法生成 | 尚无库 | 连接确定性 Kociemba/等价 3×3 solver；定义面转坐标；任意六面合法 scramble 测试 |
| 操作原语 | 当前 Panda tokens 与魔方无关 | grasp/release、support、rotate_face、regrasp、reorient 等有状态技能；多物体抓持和双臂碰撞管理 |
| 学习式技能 | 未找到目标 checkpoint | 确认 policy repository/checkpoint、依赖版本、视觉输入 modality、状态顺序、gripper 输出、动作块长度、时序和成功/失败条件 |
| LLM planner | 有自然语言任务计划和队列代码 | 将“求解魔方”改为高层阶段状态机；只准调用技能 catalog，不直接生成 joint targets。每次一步，成功回报后再发布下一技能 |
| 执行监控 | 尚未有魔方状态和物理姿态协调 | 比较观测状态与预期状态。状态不一致、滑落、接触失败、相机遮挡或超时都 stop sequence 并重新观测 |
| 评测 | 尚无基准 | 感知和面 orientation accuracy、五面补全 exact rate、solver exact recovery、单 face turn success、regrasp recovery、全局解法成功率和每次 inference 时延 |

## 分阶段计划

### P0：需求合同和基线冻结

- 在目标 `RUA_Rubik-s-Cube` 仓库中写明可调用 API、技能格式、模型输入输出、失败/超时语义和运行依赖。远端 `main` 在本轮文档初始化前为空，项目代码合同仍需建立。
- 优先验证 G2 Ominipicker 移动底盘双臂 URDF 和腕 RGB 接口；通用移动底盘双臂是替代路线，G1+DEX1-1 保留为双足可选对照。
- 定义模拟 RGB/RGB-D topics 或直接图像 interface、左右手相机 frames、关节 order、夹爪正负方向、face turn convention 和 task success criteria。
- 交付物 `architecture.md`、锁定模型/依赖表、Observation/Skill schema。
- 门槛是 URDF/Xacro 所有 mesh 解析，模型每关节 limits 有值，视觉传感器帧与机械臂 TCP 关系定义。

### P1：机器人模型与仿真最小闭环

- 优先在一个候选 simulator 完成目标 URDF 导入，核对关节 axes、limits、inertial/collision mesh 和坐标系；低层策略或相机接口有兼容疑点时，再用第二候选平台对照。
- 若采用移动底盘，先将底盘停靠并固定在桌面工位，以隔离导航因素。测试双臂能否到达魔方夹持、转面和补拍姿势。若改用 G1 双足对照，再锁定下肢或评估稳定站姿。
- 参考 `reBot_RS_Camera-Follow` 的 RGB-D 采样、目标三维滤波、相机运动补偿、视觉伺服和桌面保护结构。将手掌识别替换为魔方检测和位姿追踪，并新增独立的魔方静止许可。
- 对两种魔方初始化模式验证目标跟踪。仅当目标置信度足够且新图像帧内的位置、平移速度和角速度持续满足配置阈值时开放抓取。相机丢帧或目标重新运动时清空稳定计数。
- 为用于桌面跟踪的相机添加 optical frame 和 RGB/RGB-D sensor。通过已知桌面和标定物验证视野、深度、外参及目标相机运动补偿。
- 为魔方每一层建可独立旋转 joint，先测试支撑和摩擦，不接 policy。
- 交付模型包、启动入口、sensor stream 可视化和单个臂关节/夹爪 smoke test。
- 门槛是腕部视频连续帧无丢失、TF 变换正确、两臂可夹持不碰撞，机器人和底盘回到工位复位姿态后结果可重复。

### P2：视觉读取与五面补全

- 从相机固定方向读面 patch 和 grid cells。对颜色空间做 camera white balance/lighting calibration，输出 `face_id`、orientation、九格颜色、每格置信和整面质量。
- 用红/绿/蓝或六色 calibration dataset 在正常/反光/遮挡/曝光变化下测试。低于置信阈值时停止 decode，移动/更换观察面并重读，不编造格色。
- 规范 U/R/F/D/L/B 面绕向和相邻格拓扑。将 5 面识别结果映射为 cubie partial assignment。用剩余中心颜色判定缺面色，再枚举 corner/edge cubie 完整候选并执行六色计数、角 twist sum、棱 flip sum、corner/edge permutation parity 检查。
- 如果约束给出零解或多解，输出 `uncertain`，由 LLM 阶段调度器调用预定义的 `reorient_cube` 技能，让机械臂把魔方翻转到可见第六面。读取后按记录的姿态变换映射面方向，再调用 `restore_cube_pose` 将魔方送回约定工作位并确认没有滑动或转面漂移。
- 机器人恢复工作位后重读可见面并合并此前观测。状态解析器输出唯一合法的完整 `54 facelets`、置信度和合法性报告。面方向、朝向或格色仍有不确定时继续请求补拍，不让 LLM 凭语言补色。
- LLM 接收结构化颜色、朝向、置信度及状态合法性结果，负责选择“接受唯一补全”“触发补拍”或“进入求解”阶段。第六面补全和合法性判断由确定性状态解析器完成。
- 在公开/生成的 scrambles 上离线验状态解析器。不要等机械臂动作接入才测试相机和解码。
- 门槛是项目预注册置信阈值和光照集上的读面指标通过，100% 状态 legality checker 拒绝注入的非法状态。

### P3：确定性解法与面旋转模型

- 独立接入 Kociemba/等效 3×3 solver，输入合法 54 facelets，输出面转序列、长度和坐标 convention。
- 用 solved、one-move、known scramble、任意合法 scramble 做 solver inverse test。
- 将求解步骤映射为高层规划器的子目标，例如“把 F 顺时针转 90°”，不让 LLM 改写 cube state。
- 建立 cube-state simulator，逐面应用 move sequence 后检查 solved state。
- 门槛是已定义 scramble suite 均可精确恢复 solved state，face convention 转换端到端一致。

### P4：低层动作策略和双臂接触原语

- 先仅训练/验证单个稳定 `grasp_and_stabilize_cube` 和 `place_and_release_cube`。然后逐个增加 `rotate_face(U|R|F|D|L|B, direction)`、`regrasp`、`reorient_cube` 和 `restore_cube_pose`。
- 策略输入应含腕 RGB/RGB-D、当前 joint/夹爪状态、目标面、目标方向和预计 cube pose。输出 joint/EEF delta、gripper target、action horizon 和 completion/confidence。
- 将 `rotate_face`、`reorient_cube` 和 `restore_cube_pose` 作为 closed-loop skills。执行中持续追踪魔方与接触，达到目标角度/图像终态或回到约定工作位后才报成功。中途滑动、collision、force/torque/pose error 或 timeout 触发停机、保稳、重新估计后恢复。
- 由两个手分别支撑 cube 和拨动目标面，下一次 move 可切换两臂角色。不是一次性放出整个求解动作列。
- 门槛是抓取固定、整颗魔方重定向、单层 `rotate_face` 与放下技能可分别执行并复核。每种面转按面/方向重复测试，恢复失败轨迹，URDF 关节/夹爪安全 limits 不被破坏，模型适配目标 simulator 的镜头和时序分布。

### P5：LLM 阶段调度、状态机与单步反馈

- 在 `RUA_Rubik-s-Cube` 新增 task adapter。LLM 先输出观察请求，机器人返回图像引用、`CubeTargetReport`、静止状态和可选的合法 cube state。LLM 收到报告后才输出下一条技能指令。
- 动作 vocab 是经注册的语义技能和参数，至少区分 `grasp_and_stabilize_cube`、`reorient_cube`、`rotate_face`、`place_and_release_cube`。`reorient_cube` 用于改变整颗魔方朝向，`rotate_face` 用于改变魔方的层状态。Planner 每次调用一个技能，执行器检查白名单、参数范围和前置条件。
- 上层状态可含 `OBSERVE_SCENE`、`TRACK_CUBE`、`WAIT_FOR_STOP`、`TARGET_STABLE`、`CUBE_STATE_READY`、`SKILL_REQUESTED`、`VERIFY_RESULT`、`RECOVER`、`COMPLETE`。LLM 提议阶段转移，状态机和 validator 对阶段合法性做校验。
- 每次技能成功后，重读腕部画面并更新 cube orientation/state。不一致时不向后继续；根据故障类别选择重抓、重读、plan suffix recompute 或人工查看。
- 为 observation/skill command/skill result 加 session ID、sequence ID、precondition hash、timeout、idempotency 和完整审计日志，避免断线后重复转面。
- 门槛是 mock RUA backend 可以在硬件不接入时验证技能合同、重复/乱序/超时请求和 recovery。

### P6：全链路仿真与压力测试

- 对随机合法 scramble 从相机图像输入跑完 observe、五面补全/补拍、solver、逐技能调用、每步再观察，直到 solved。
- 做错颜色、移动相机、遮住第六面、grasp slip、动作超时、某一步执行失败、FPS 下降和 TCP 断线故障注入。
- 记录 face perception accuracy、五面唯一状态率、每 face turn accuracy、动作成功率、恢复成功率、端到端 solve rate、每步耗时、机器人 collision/limit violation。
- 只有状态估计与单动作闭环门槛稳定后，才进行完整多步任务；完整任务成功后再做仿真到真实迁移考核。

## 平台选择门槛

先将目标策略模型/代码和仓库中的场景候选作为兼容性硬约束，再比较模拟器。对每个平台回答：

1. 官方/仓库是否提供目标机器人的全量 URDF/MJCF/USD 资产，mesh 和许可证完整吗？
2. 双臂 joint/夹爪联动和桌面 cube 接触是否稳定且速度够？
3. 是否能生成左右腕部 RGB；需要的 sensor 有没有深度、噪声和频率模型？
4. VLA 的相机分辨率、坐标、control frequency、joint order 和 action chunk 是否兼容？
5. Windows 当前环境能否运行，有没有经过验证的 Python/ROS integration？

可按子阶段用不同工具，例如 MuJoCo 做策略训练/闭环技能，ROS 2 或另一套渲染模拟器检查相机链。此时先固定各仿真坐标与时间戳合同。

## 本机差距和注意事项

- `LLM_VLA` 的 `panda_joint1/2` 及 `left_2rad`、`right_2rad`、`lift_up` 动作合同不能复用来控制 G1 的 41 个 URDF joints 或 G2 的 57 个 joints。新增机器人适配器应隔离，不可修改 Franka 语义后默默兼容。
- 当前环境已装 Isaac Sim/Lab，但未检测到 ROS 2 CLI、Xacro、`check_urdf` 或 MuJoCo/PyBullet/Pinocchio Python 包。缺工具本身不构成必须选 Isaac Sim 的理由；要选 Gazebo/ROS 2 时应先计划安装适配环境。
- G2 URDF 中的 camera link 只是机械安装结构，不会自行产生图像。仿真要单独添加 RGB/RGB-D sensor，并验证其数据能映射到 EVA/RUA observation schema。
- 通用移动底盘路线先可固定底盘和停止导航，避免把自主导航列入魔方操作的前置子任务。
- 相机外壳 link 不代表有相机数据。必须分别验证描述 link、sensor plugin/API、输出来帧、时间戳、TF、图像标定和网络 RUA adapter。
- 当六种颜色完整且每色 9 格时，还不保证魔方合法，必须验证 cubie orientation 和 parity。
- 不把求解器输出一次性扔进 action server。逐步验证能在一动作滑脱后减小状态分叉和恢复成本。

## 交付物和完成标准

1. 一个带来源/commit/license 的机器人选择表及完整 URDF/Xacro/mesh 清单。
2. 一份平台无关 RUA Observation/Skill API 与任务状态机合同。
3. 仿真 Robot+Cube 场景、双腕 RGB/RGB-D 流、坐标标定和固定姿态基线。
4. Cube vision decoder、合法状态 validator 和 deterministic solver 集成。
5. 一动作一个闭环的双臂 grasp/turn/regrasp 库及仿真策略检查点。
6. 可记录感知、求解、物理状态一致性、动作失败和 recovery 的端到端测试报告。

项目达到下列结果才可声明“仿真魔方任务完成”：

- 合法状态输入可被独立 solver 求解并通过 cube state simulator 回放。
- 相机读面结果或唯一五面补全状态能在 held-out scramble/lighting test 达到预先设定的阈值。
- 每项基本手部原语可重复执行并在每步后确认实际状态。
- 故障注入时系统会暂停并恢复/重新读状态，不继续盲目执行剩余动作。
- 全链路在规定 scramble set 上统计 solve rate、失败类别和完整动作日志。

## 来源

- [Destiny916/LLM_VLA](https://github.com/Destiny916/LLM_VLA) 与本地 `harness/` 源文件：现有能力边界。
- [Destiny916/RAG-private](https://github.com/Destiny916/RAG-private)：RUA、PEAR、Harness VLA 和高低层策略研究线索。本计划参考了本机检索到的论文笔记。访问仓库可能需要 GitHub 身份验证。
- [AgiBot G2 URDF 和硬件 adapter](https://github.com/Noietch/EVA-CLIENT/tree/main/src/robots/zoo/agibot_g2)。
- [AgiBot G2 camera mapping / fake node](https://github.com/Noietch/EVA-CLIENT/tree/main/examples/hardware/agibot_g2)。
- [dual_yam URDF 和 evaluation](https://github.com/Noietch/EVA-CLIENT/tree/main/src/robots/zoo/dual_yam)。
- [franka_ros2 D405 wrist camera and Robotiq xacro](https://github.com/frankarobotics/franka_ros2/tree/jazzy/franka_description_extensions/franka_vision_and_manipulation_kit/accessories)。
- [reBot RS Camera Follow 参考](https://github.com/Yang-Ci/reBot_RS_Camera-Follow)，B601-RS 单臂手掌跟随及夹爪控制项目。其目标检测对象为手掌，需为魔方实现专用检测与静止许可。GitHub 未识别出仓库 license。
- [RUA_Rubik-s-Cube 目标仓库](https://github.com/Destiny916/RUA_Rubik-s-Cube)，远端 `main` 分支在 2026-12-10 检查时为空。
- [Unitree G1 官方 URDF/ROS description](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/g1_description)，作为可选双足对照。
- 本计划的 GitHub 文件/仓库查询在 2026-12-10 进行。链接可能随上游迭代改变，模型及 mesh 发布前须再次核验。
