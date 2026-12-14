# RUA 双臂魔方任务：平台选型和缺项实施计划

**日期：** 2026-12-11

**状态：** 实施中。合法状态校验、五面唯一补全、确定性解法回放、G2 MuJoCo 场景、RGB-D 贴纸簇跟踪、方向规范化 facelet 解码和 mock executor 单步任务协调已通过测试。当前剩余工作集中在真实 RUA/相机/机器人适配、接触操作和硬件验证。

**目标：** 使用 AgiBot G2 + Ominipicker 轮式底盘双臂机器人，观察、求解并闭环拧好标准 3×3 魔方。仿真器按模型导入、传感器和技能接口验证结果选择。

## 结论

GPT-6.2-sol planner 已实现受限的注册技能选择接口，并在 Windows 正常仿真入口完成在线追踪、抓取、读面、缺失面补拍、U 和 D2 单技能调度。`rua_runtime.py` 串接双腕 RGB-D 面片累积、唯一五面补全、确定性求解和逐个技能后置条件检查。U 已通过接触与新图像核验。D2 正常桌面路径已通过一次有界工位搜寻进入首转，但首转或第二次夹取会丢失右手双指接触，另有转后相机未识别面片的情况。D2 未推进 solver 队列。实体传感器与机器人控制器尚待接入。

五面补全对有效、朝向已知的标准 3×3 状态可以用角块和棱块合法性约束确定。要将识别结果固定到统一的 U/R/F/D/L/B 方向，校验每种颜色九格、角/棱块方向和置换约束；状态多解、低置信或不合法时应重拍并读第六面。

`LLM_VLA` 可参考 LLM 将任务拆分为技能并应用对话状态的规划结构。其 Franka 关节动作合同不用于 G2。魔方项目定义独立的 G2 技能清单和视觉反馈后端。

实施平台固定为轮式底盘双臂机器人 AgiBot G2 + Ominipicker。MuJoCo 4.1.0 可加载保留完整 URDF 惯性的模型并输出左右腕 RGB-D。Windows 与 WSL Ubuntu 24.04.5 均已通过 G2 转换/渲染 smoke test。位置 IK 仅做过预抓取抽样，侧向接触处仍有夹爪基座碰撞穿透，抓持和面转尚未验证。只有确实需要双足外观或行走时再增加 G1 的平衡和运动工作。

场景统一为 G2 停靠在桌前，魔方位于桌面可达区域。测试“随机位置放置后静止”和“随机运动一段时间后停止”两种模式。两种模式都先通过视觉跟踪确认目标位姿，动态模式还要等待平移与朝向同时稳定。逻辑魔方状态可由任务输入直接提供，也可由机器人按需读取。详细的 LLM/RUA 往返、目标报告和技能接口见[工作流架构](workflow_architecture.md)。

## 公开模型筛选

| 候选 | 已核实结构 | 传感器实况 | 用途与缺口 |
| --- | --- | --- | --- |
| **[AgiBot G2 Ominipicker URDF](https://github.com/Noietch/EVA-CLIENT/blob/3dd210a0be767257a2bf5f7c2ba32e7d3d226c23/src/robots/zoo/agibot_g2/assets/g2_description/urdf/G2_rokae_ominipicker.urdf)** | 轮式底盘、人形上身，双 RoKAE 7DoF 臂、Ominipicker 夹爪、左右腕 camera 固定 link | URDF 无 sensor/plugin。EVA 实机 adapter 有左右腕 RGB stream；项目转换脚本已添加双腕仿真 RGB/RGB-D 相机 | **当前实施平台。** 上游 URDF 与网格已固定到指定 commit；仿真 RGB-D 贴纸跟踪已测试，相机外参仍需标定，夹爪接触仍未验证 |
| 通用移动底盘 + 双臂夹爪 | 按场景选轮式底盘和两支机械臂 | 可配置模拟器 RGB/RGB-D 和 camera topics | 灵活、不依赖厂商人形形态，但需自己拼接 URDF、底盘稳定性、相机和运动接口 |
| [Unitree G1 DEX1-1 官方 URDF](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf) | 29 DoF 双足人形，双臂，DEX1-1 双指手。XML 可解析，42 links、41 joints | 没有相机 link/sensor | 可选双足对照。需要增加腕相机，锁定站姿并验证平衡/接触。用户目前并不要求双足 |
| [EVA-CLIENT dual YAM](https://github.com/Noietch/EVA-CLIENT/blob/main/src/robots/zoo/dual_yam/assets/yam.urdf) | 双臂和双指夹爪、腕 camera 壳体 | 只有 `wrist_camera` visual mesh，未见 sensor、话题或 camera plugin | 适合在现有 dual_yam sim evaluation 路线上试转面原语。不能只靠现有 URDF 做视觉闭环 |
| [Franka D405 + Robotiq 2F-85 Xacro](https://github.com/frankarobotics/franka_ros2/blob/jazzy/franka_description_extensions/franka_vision_and_manipulation_kit/accessories/robotiq_gripper_with_realsense_camera.xacro) | Robotiq 2F-85、腕相机安装座、D405 xacro | 包含 RealSense 传感器描述；传感器 driver/仿真 plugin 需按运行端另外启动 | 可借用相机 mount、sensor optical frame 和 gripper 组合方式。单臂 Franka 配件，不是人形整机 |
| [ROSClaw G1 e-URDF zoo](https://github.com/ros-claw/rosclaw/tree/main/e-urdf-zoo/g1) | 附带 G1 MJCF、e-URDF 和占位 `robot.urdf` | 没有腕部 RGB/RGB-D | 占位 URDF 明确说明实际运动学在 MJCF/e-URDF，不作为直接导入目标；可参考模型注册和 MuJoCo 支持 |

GitHub 上 [Unitree 官方 G1 描述说明](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/README.md)列出 `g1_29dof_mode_15_with_dex1_1` 为带 DEX1-1 双手的 G1 变体。仓库根许可证被 GitHub API 报告为 BSD-3-Clause。确认供应商 mesh 文件的再分发条件后再复制或提交资产。

GitHub [EVA-CLIENT](https://github.com/Noietch/EVA-CLIENT/tree/main/examples/hardware/agibot_g2) 的 AgiBot G2 README 记录真实手部 RGB 摄像头和无需 GDK 的 fake node。该机器人仓库根许可为 Apache-2.0。实机驱动说明不等于现成 Gazebo/Isaac/MuJoCo 相机插件。

**建议的选型路径**

1. G2 Ominipicker 已作为实现平台，固定底盘做桌面魔方操作，不接导航/移动任务。位置 IK 探测的预抓取工作区限制在魔方中心 x=0.76–0.87 m、z=0.78–0.82 m。侧向实际接触姿态出现夹爪碰撞穿透，需先修正后再测抓取。
2. 若 G2 仿真 sensor 或策略资产不足，比较通用移动底盘 + 双臂夹爪与 `dual_yam` 操作基线。
3. 只有未来需要双足展示或行走能力时，再引入 Unitree G1 + DEX1-1，并增加站立控制和平衡评测。
4. MuJoCo 4.1.0 已在 Windows 与 WSL Ubuntu 24.04.5 的 Python 3.12 环境通过模型转换和 RGB-D 渲染 smoke test。WSL 配置也可用于后续 Linux/ROS 2 适配。

## 当前缺项

| 子系统 | 已有依据 | 需要建设或核对的项目 |
| --- | --- | --- |
| RUA | 论文笔记给出了 LLM/规划器调用冻结策略的先例 | 定位用户具体 RUA 源码/接口，锁定 Git commit、动作 skill schema、observe/act 频率、失败信号和终止约定 |
| 机器人模型 | 公开 G1、G2、dual_yam URDF 候选 | 末端可达性、工位布局、手指接触面、夹持力、URDF mesh 闭合、固定底座/稳定站姿和碰撞性能 |
| 相机 | G2 有实机 RGB key，Franka xacro 有 D405 mount/sensor 参考 | 两侧腕部 transform、optical frame、分辨率/FOV、depth range/噪声、渲染插件、图像标定、模拟/策略输入分辨率匹配 |
| 魔方资产 | 场景已含六面 54 个贴纸的单刚体魔方 | 分层旋转 joint/关节、层间摩擦与间隙、旋转限位和双臂接触模型 |
| 视觉状态 | `cube_vision.py` 目标跟踪与 `cube_facelets_vision.py` 可见面 RGB-D 分割、中心色 face ID、3×3 grid 和 canonical orientation 已在渲染帧测试 | 实际照明色标定、关节驱动相机运动补偿、多帧位姿融合、六面观测和相机标定 |
| 五面补全 | `rubik_partial.py` 已实现 canonical 54-facelet 候选枚举、完整合法性验证和唯一解判定 | 接入方向规范化的图像五面结果，验证低置信、误识别和补读第六面的流程 |
| 解法生成 | 已接入 `rubik-solver-py` 并加入逐解法回放校验 | 扩充面转坐标、合法 scramble 和状态边界测试 |
| 操作原语 | 已有语义 skill planner 和 G2 位置 IK 可达性初探 | grasp/release、support、rotate_face、regrasp、reorient 的实际执行和状态反馈；多物体抓持和双臂碰撞管理 |
| 学习式技能 | 尚未在项目仓库、LLM_VLA 或 EVA-CLIENT checkout 中找到 G2 兼容 checkpoint | 搜索兼容策略权重并验证来源、许可、视觉/状态输入、夹爪输出、单技能时序和成功判据，或实现低速视觉伺服基线 |
| LLM planner | 有自然语言任务计划和队列代码 | 将“求解魔方”改为高层阶段状态机；只准调用技能 catalog，不直接生成 joint targets。每次一步，成功回报后再发布下一技能 |
| 执行监控 | mock runtime 已协调逻辑状态、solver move 与 facelet postcondition。尚无真实物理姿态反馈 | 接入实际视觉/关节状态，与预期状态比较。状态不一致、滑落、接触失败、相机遮挡或超时都暂停 sequence 并重新观测 |
| 评测 | 尚无基准 | 感知和面 orientation accuracy、五面补全 exact rate、solver exact recovery、单 face turn success、regrasp recovery、全局解法成功率和每次 inference 时延 |

## 分阶段计划

### P0：需求合同和基线冻结

- 已获取并检查 G2 Ominipicker URDF 和随附网格，将上游 commit 锁定为 `3dd210a0be767257a2bf5f7c2ba32e7d3d226c23`。`scripts/convert_g2_to_mjcf.py` 已固化 mesh/material 规范化、14 个 mimic 约束、4 个 loop 约束和双腕 RGB-D camera 构建。
- 优先验证 G2 轮式底盘双臂 URDF 和左右腕 RGB/RGB-D 输出；通用移动底盘双臂是备用路线，G1+DEX1-1 保留为可选对照。
- 定义左右腕彩色图和深度图的同步方式、相机 frames、关节顺序、夹爪开合方向、face turn 坐标约定和技能结果合同。
- LLM 使用 GPT-6.2-sol 选择已注册技能。机器人后端持续执行视觉闭环，回报 `completed`、`needs_regrasp` 或 `failed`，不从 VLA 动作块兼容性推导控制接口。
- 交付物为锁定模型/依赖表、Observation/Skill schema 和可复现的仿真导入步骤。工作流架构见 `workflow_architecture.md`。
- 门槛是 URDF/Xacro 所有 mesh 解析，模型每关节 limits 有值，视觉传感器帧与机械臂 TCP 关系定义。

### P1：机器人模型与仿真最小闭环

- `urdf2mjcf==0.2.39` 与 MuJoCo 4.1 经项目适配脚本加载 G2 模型，结果含 59 bodies、46 joints、32 actuators、102 个机器人 geoms 和 18 个 equality constraints。转换脚本替换 Ominipicker swept-hull collision，加入左右手 base 与各 8 个活动指节 convex collision。URDF 惯性主轴对角化精确保留 link 系惯性张量；完整 URDF 规范化入口测试通过。
- G2 仿真初始夹爪主关节对齐固定版 EVA-CLIENT home 向量的 `-0.785 rad`。EVA G2 teleop 配置将 `0 rad` 映射为 open、`-0.785 rad` 映射为 close；但当前 MuJoCo 厂商手指网格按 URDF mimic 比率运动时，指间几何距离随角度的变化与该动作语义相反。启用 mimic 与球铰闭环后，home 姿态连接点总残差约 35–39 mm；只释放并优化内指两个从动关节后残差仍为 24.18 mm。故该 home 数值只用于重现 EVA 初始向量，不可当作仿真张开姿态，抓取/夹爪动力学尚未验证。
- 新增可选 EVA G2 ZMQ 客户端，读取 `WireObservation` 中的 24 维关节位置及三路彩色图像，并将一个 24 维关节位置目标编码为 `WireAction`。Windows 与 WSL 的本机回环测试覆盖新帧获取、跳过无效帧、拒收重复时间戳、BGR 转 RGB 和关节目标校验。EVA fake node、GDK 节点与 `CubeTaskRuntime` 执行器的集成仍待验证。
- `convert_g2_to_mjcf.py` 已在左右腕 link 添加 RGB-D 相机，固定姿态 smoke test 及场景运行器均能输出 640×480 RGB 与深度帧。相机目前依据初始姿态瞄准桌面工位中心，外参是假设值，需用实测安装位姿和图像检查校准。
- 基于位置 IK 和 MuJoCo 几何检查，双臂分别能从当前初始姿态将末端中心移到魔方侧面预抓取偏移约 90 mm、目标高度 0.78–0.82 m，魔方中心 x≤0.87 m 的抽样工作区内，位置误差 <0.5 mm 且该初始预抓取对测试无碰撞。x=0.90 m 边缘位开始出现碰撞/可达性边界，默认随机 X 范围因此收紧到 0.76–0.87 m。此前使用 swept-hull 的 55 mm 侧向接触试验约有 18–24 mm 穿透；更换逐 link convex 碰撞网格后的桌面扫描仍未找到有效 pinch pose，候选有约 38–41 mm 基座穿透，故实际抓取、双臂协同、90 度转面和更大 y 范围尚未验证。
- `scripts/create_mujoco_scene.py` 与 `scripts/run_mujoco_scenario.py` 已构建带 54 色贴纸的桌面场景并执行两种 seed 场景。场景目标运动由真值轨迹驱动；视觉跟踪/解码则从 RGB-D 帧独立检测。场景命令和限制见 [G2 MuJoCo 仿真说明](simulation_setup.md)。
- `cube_vision.py` 已从仿真 RGB-D 帧检测彩色贴纸组件并跟踪世界系表面参考点。`cube_facelets_vision.py` 接收调用方同步的左、右腕部 RGB-D 视图，每次最多两路，并输出方向规范化的部分 URFDLB facelets。只有唯一且两两一致、中心位置在 `cube_size / 6` 范围内的面中心候选会被接受；并列歧义返回 `needs_reorient`。Decoder 实现提交为 `a1428c8baf8b58242f9e237445c6eedf98085391`，测试覆盖稀疏可见面有 5 个贴纸命中时仍可拟合。
- 对固定版本 G2 模型的探索性腕部相机渲染中，seed 1、3、41 得到有效 partial facelets，分别含 17、25、26 个已知格且对照真值无 oracle mismatch。seed 0、8 因中心共识有歧义而安全返回 `needs_reorient`。这些是仿真图像结果，不是实体腕部相机或机器人测试。
- 完整 G2 stationary 场景在 WSL MuJoCo 4.1.0 EGL 渲染出 640×480 RGB/depth，并报告 `stable_at_end: true`。seed 123 的 `motion_then_stop` 在 28 次观察后报告 `stable_at_end: true`。机器人关节在该运行器中保持初始姿态。
- 安装 `test`、`simulation` 和 `eva-transport` extras 后，Windows 与 WSL Ubuntu 24.04.5 全量测试均为 253 passed，两端各有两条既有的 `urdf2mjcf` Pydantic 弃用警告。
- 将 G2 移动底盘停靠并固定在桌面工位，以隔离导航因素。预抓取位置 IK 在抽样工作区已验证，实际夹持、支撑、转面和补拍姿势还需解决夹爪底座碰撞再测试。只有未来改用 G1 双足对照时，才需要锁定下肢或评估稳定站姿。
- 参考 `reBot_RS_Camera-Follow` 的 RGB-D 采样、目标三维滤波、相机运动补偿、视觉伺服和桌面保护结构。将手掌识别替换为魔方检测和位姿追踪，并新增独立的魔方静止许可。
- 两种初始化模式均已验证贴纸簇视觉检测、RGB-D 表面点投影和运动中不误报稳定。当前 tracker 以线速度和 RGB 外观变化 proxy 开放/重置稳定窗口，不估计完整角速度或魔方四元数。RGB-D 相机运动补偿和相机丢帧处理仍需接入实测关节反馈验证。
- 为用于桌面跟踪的相机添加 optical frame 和 RGB/RGB-D sensor。通过已知桌面和标定物验证视野、深度、外参及目标相机运动补偿。
- 为魔方每一层建可独立旋转 joint，先测试支撑和摩擦，不接 policy。
- 已交付模型转换、桌面场景、RGB-D stream 可视化和相机渲染 smoke test。双臂当前为固定初始姿态，尚未执行机械臂关节或夹爪动作 smoke test。
- 门槛是腕部视频连续帧无丢失、TF 变换正确、两臂可夹持不碰撞，机器人和底盘回到工位复位姿态后结果可重复。

### P2：视觉读取与五面补全

- `cube_facelets_vision.py` 接收调用方同步的最多两路腕部 RGB-D 视图，解码方向规范化的可见部分 URFDLB facelets，并按唯一、两两一致且处于 `cube_size / 6` 内的中心候选判定可见面朝向。候选打平时返回 `needs_reorient`。测试覆盖稀疏可见面有 5 个贴纸命中时仍可拟合。
- 对 AgiBot G2 仿真模型的腕部相机视角进行探索性检查时，seed 1、3、41 输出有效 partial facelets（17、25、26 个已知格），与场景真值对照未见 mismatch；seed 0、8 安全返回 `needs_reorient`。这些不代表真实相机泛化。decoder 与 `rubik_partial.py` 的 canonical 结果已由 mock runtime 协调，但相机采集、重定位坐标变换、持久观测来源和硬件 executor 尚未接入；另见下文离线 sweep 的手动组合验证。
- WSL 用固定腕部相机 mount 对 AgiBot G2 仿真模型在空中固定中心位置渲染 24 种离散朝向。10/24 产生 partial facelets，合并覆盖 53/54 格且重叠观测零分歧，内容为五个完整面及 L 面 8/9 格。离线将 L 面全部遮为未知后，`infer_missing_face` 返回唯一状态并精确匹配场景 scramble；`solve_facelets` 返回 22 步，回放至 solved。姿态扫描没有机器人运动或抓取，离线合并也未接入任务 runtime。
- 后续需做实体/目标相机的颜色与外参标定、机械臂运动补偿、跨多次重定向的物理观测融合和硬件读面适配。当前 table-plane 输入只约束中心高度，少面时的完整几何中心解仍有限。
- 对颜色空间做 camera white balance/lighting calibration，最终输出 `face_id`、orientation、九格颜色、每格置信和整面质量，并连接到 `rubik_partial.py`。
- `rubik_partial.py` 已接受 canonical 54 格状态中恰好一个完整未知面，校验已知固定中心和剩余颜色数后枚举未知面其余八格，并由状态合法性检查筛选。仅唯一候选才返回 `unique`。测试覆盖六种缺面、三个合法打乱、多解和无解。
- RGB-D 解码输出方向规范化的 partial facelets。`rua_runtime.py` 将 canonical 结果按格合并，五面完整时调用与第六面已有读数一致的唯一补全，冲突或技能结果不符时进入受限重观测。G2 仿真入口已连接持件补拍和回位验证。细粒度格置信融合与实体相机补拍仍待验证。
- 统一采用经过标定的正常照明。记录颜色校准参数、相机白平衡和桌面光照配置。低于置信阈值时停止 decode，调整观察姿态并重读，不编造格色。
- 规范 U/R/F/D/L/B 面绕向和相邻格拓扑。将 5 面识别结果映射为 cubie partial assignment。用剩余中心颜色判定缺面色，再枚举 corner/edge cubie 完整候选并执行六色计数、角 twist sum、棱 flip sum、corner/edge permutation parity 检查。
- 如果完整面不足五个或约束给出零解、多解，由 LLM 阶段调度器调用 `inspect_missing_faces`。G2 技能内部执行有界整体转动、双腕 RGB-D 补拍和恢复原工作姿态，持续检查左手支撑、碰撞、桌面接触及层漂移。新位姿的回位误差小于 4 mm 和 5° 后才提交面片，再由状态解析器合并并判断唯一合法补全。
- 机器人恢复工作位后重读可见面并合并此前观测。状态解析器输出唯一合法的完整 `54 facelets`、置信度和合法性报告。面方向、朝向或格色仍有不确定时继续请求补拍，不让 LLM 凭语言补色。
- LLM 接收结构化颜色、朝向、置信度及状态合法性结果，负责选择“接受唯一补全”“触发补拍”或“进入求解”阶段。第六面补全和合法性判断由确定性状态解析器完成。
- 每次启动场景前，从 solved cube 应用标准面转序列生成 scramble，并在构建机器人场景前校验中心面、每色九格、角块/棱块唯一性、角扭转和棱翻转总和以及两类置换奇偶性。随机状态非法时不创建场景。
- 用公开和项目生成的合法 scrambles 离线验证视觉状态解析器。
- 门槛是在固定的标定正常照明与预先注册的置信阈值下通过读面指标，状态合法性检查拒绝全部注入的非法状态。

### P3：确定性解法与面旋转模型

- `rubik_solver_adapter.py` 已接入 `rubik-solver-py`，输入合法 54 facelets，返回标准面转序列，并回放检查结果为 solved state。
- 使用 solved、one-move、固定种子的 25 步合法 scramble 和非法输入验证 solver wrapper。
- 将求解步骤映射为高层规划器的子目标，例如“把 F 顺时针转 90°”，不让 LLM 改写 cube state。
- 建立 cube-state simulator，逐面应用 move sequence 后检查 solved state。
- 门槛是已定义 scramble suite 均可精确恢复 solved state，face convention 转换端到端一致。

### P4：视觉引导的双臂接触技能

- 先实现并验证 `track_cube_until_stable`、`grasp_and_stabilize_cube` 和 `place_and_release_cube`。再实现 `rotate_face(U|R|F|D|L|B, direction)`、`reorient_cube`、`restore_cube_pose` 和正常夹取 `regrasp`。
- 视觉控制器输入含左右腕 RGB/RGB-D、关节与夹爪状态、目标面/方向和 cube pose。按配置的力、速度、工作空间和接触阈值生成受限控制目标，并持续回读视觉与关节状态。
- `rotate_face`、`reorient_cube` 和 `restore_cube_pose` 持续检查魔方姿态、接触和期望逻辑状态。技能回报 `completed`、`needs_regrasp` 或 `failed`。只有后置状态验证通过才推进任务。
- 若连续两个 face turn 之间抓持或接触不合适，先保持魔方安全，回到桌面上已定义的正常抓取姿态，执行 `regrasp`，重新读取魔方整体朝向与贴纸状态，再允许 LLM 选择后续面转。该恢复步骤按需触发，不在每次旋转后强制复位。
- 评估左右手支撑和拨转角色及手臂可达位。每种面/方向均验证重复成功率和复位后的恢复能力，不依赖一次性执行完整解法动作列。

### P5：GPT-6.2-sol 阶段调度、状态机与单步反馈

- `rua_planner.py` 已提供 OpenAI-compatible GPT-6.2-sol planner 适配器，只能返回一个注册语义技能。调用方提供当前阶段允许技能集和结构化 observation。面转请求还会被校验为 solver 给出的精确下一步。
- `rotate_face.quarter_turns` 与标准 URFDLB 记法一致，正数表示从目标面外侧观察的顺时针转动，带撇号的 solver move 为负数。执行器须结合魔方当前姿态将此语义映射到世界轴和手臂运动。
- 本机已用现有 Codex provider 配置 `LLM_BASE_URL`、`LLM_API_KEY` 和 `LLM_MODEL=gpt-6.2-sol` 的用户环境变量。正常入口在线调用六项技能，U 验证通过，D2 因 `carry_path_blocked` 进入恢复。请求显式标识应用，提示词提供当前可用技能的参数 schema。凭据保存在本机配置中。
- `rua_runtime.py` 已通过 mock executor 验证单步技能、solver move guard、执行 postcondition 和转面后的 RGB-D 部分状态逐格核对。真实 RUA task adapter、图像引用和 `CubeTargetReport`、真实技能 executor、物理状态回读、timeout/idempotency 审计仍待接入。
- 动作 vocab 是经注册的语义技能和参数，至少区分 `grasp_and_stabilize_cube`、`reorient_cube`、`rotate_face`、`regrasp`、`place_and_release_cube`。`reorient_cube` 用于改变整颗魔方朝向，`rotate_face` 用于改变魔方的层状态。GPT-6.2-sol 每次输出一个技能，执行器检查白名单、参数范围和前置条件。
- 上层状态可含 `OBSERVE_SCENE`、`TRACK_CUBE`、`WAIT_FOR_STOP`、`TARGET_STABLE`、`CUBE_STATE_READY`、`SKILL_REQUESTED`、`VERIFY_RESULT`、`RECOVER`、`COMPLETE`。LLM 提议阶段转移，状态机和 validator 对阶段合法性做校验。
- 每次技能成功后，重读腕部画面并更新 cube orientation/state。不一致时不向后继续；根据故障类别选择重抓、重读、plan suffix recompute 或人工查看。
- 为 observation/skill command/skill result 加 session ID、sequence ID、precondition hash、timeout、idempotency 和完整审计日志，避免断线后重复转面。
- 门槛是 mock RUA backend 可以在硬件不接入时验证技能合同、重复/乱序/超时请求和 recovery。当前 planner 的 schema、available-skill 及 solver move guard 测试已通过。

### P6：全链路仿真与压力测试

- 对随机合法 scramble 从相机图像输入跑完 observe、五面补全/补拍、solver、逐技能调用、每步再观察，直到 solved。
- 在固定的标定正常照明下，注入状态识别错误、目标跟踪丢失、grasp slip、动作超时、单步执行失败、FPS 下降和 TCP 断线。
- 记录 face perception accuracy、五面唯一状态率、每 face turn accuracy、动作成功率、恢复成功率、端到端 solve rate、每步耗时、机器人 collision/limit violation。
- 只有图像状态估计、预抓取/夹持和单动作闭环门槛稳定后，才进行完整多步任务。当前可达性结果仅覆盖预抓取位置 IK，不是抓取验证。完整仿真任务成功并取得硬件和控制策略后，再做仿真到真实迁移考核。

## 平台选择门槛

以 G2 Ominipicker URDF、网格、闭环夹爪约束和腕部传感器为兼容性条件选择模拟器。对候选平台回答：

1. 官方/仓库是否提供目标机器人的全量 URDF/MJCF/USD 资产，mesh 和许可证完整吗？
2. 双臂 joint/夹爪联动和桌面 cube 接触是否稳定且速度够？
3. 是否能生成左右腕部 RGB；需要的 sensor 有没有深度、噪声和频率模型？
4. 是否能从 Python 稳定控制关节、抓手和物理接触，并逐动作读取观测？
5. Windows 或 WSL 是否有经过验证的 Python 接口、GPU 渲染和仿真执行方式？

可按子阶段用不同工具，例如 MuJoCo 做策略训练/闭环技能，ROS 2 或另一套渲染模拟器检查相机链。此时先固定各仿真坐标与时间戳合同。

## 本机差距和注意事项

- 对用户提供的 `LLM_VLA`，复用的是 LLM 分阶段拆任务、维护对话状态和通过结构化结果逐步选择技能的逻辑参考。其 Franka 动作 token 不作为 G2 控制接口。
- 本机为 Windows，已安装 WSL 2 / Ubuntu 24.04 和 NVIDIA GeForce RTX 5080，WSL 内可访问 GPU。G2 仿真和相机管线以实际导入、渲染 smoke test 为准，不因本机存在 Isaac Sim 而预先限定模拟器。
- G2 URDF 中的 camera link 只是机械安装结构，不会自行产生图像。仿真要单独添加 RGB/RGB-D sensor，并验证其数据能映射到 EVA/RUA observation schema。
- G2 轮式底盘在桌面工位固定，避免把自主导航列入魔方操作的前置子任务。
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
- 相机读面结果或唯一五面补全状态能在独立 scramble 与桌面位置测试中达到预设阈值，照明保持为标定的正常光照。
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
