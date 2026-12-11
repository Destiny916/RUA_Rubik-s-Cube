# RUA Rubik's Cube

使用 RUA 高层任务调度和双臂机器人技能，在仿真桌面场景中开发标准 3×3 魔方任务。

## 首选平台

AgiBot G2 + Ominipicker 轮式底盘双臂平台。当前仿真固定底盘停靠在桌前，覆盖随机放置后静止和随机运动后停止两种魔方场景。

## 目标控制流程

LLM 根据任务请求观察。机器人返回图像引用、目标跟踪报告，并按需返回贴纸状态。已提供合法魔方状态时可以跳过贴纸读取。目标架构中，LLM 逐项调用抓取固定、整颗魔方重定向、指定面转动和放下技能，机器人每步返回执行状态与新观察。

`rua_runtime.py` 已提供确定性的 mock runtime coordinator。它从 `track_cube_until_stable` 开始，要求新鲜目标帧满足稳定时长、置信度、线速度、角速度和位姿格式后才开放 `grasp_and_stabilize_cube`。只有执行器明确确认持有相同目标后才允许读面、重定向和转面。每个转面动作须收到匹配的执行回报和 post-turn RGB-D facelet 观测，观测中所有已知格都必须与预测状态一致后才推进队列。失败或证据不匹配时只开放安全重观测技能。执行器 observation ref 与持有状态会进入下一轮 planner observation，RuntimeStep 记录 runtime wall-clock duration。相机采集、相机/world 到 canonical 的变换、GPT endpoint 和机器人控制器仍由外部适配层提供。

该 runtime 目前只通过 scripted planner 和 mock executor 仿真测试。稳定门控和持有标志是 adapter contract 检查，不代表当前本机有 RGB-D target-report adapter 或抓取策略。它不代表实际 RGB-D 采集、G2 关节运动、抓取、魔方重定向、分层面转或释放已连接或验证。

## 文档

- [工作流架构](docs/workflow_architecture.md)
- [可行性和分阶段实施计划](docs/implementation-plan.md)
- [G2 MuJoCo 仿真构建与运行](docs/simulation_setup.md)

## 当前阶段

- 安装 `test`、`simulation` 和 `eva-transport` extras 后，Windows 与 WSL 全量测试均为 253 passed。两端各有两条既有的 `urdf2mjcf` Pydantic 弃用警告。
- Runtime 集成测试覆盖稳定追踪门控、抓取/持有确认、跨观察累积、冲突后安全重观测、唯一五面补全、每个 face turn 后的图像状态核对、按序单步转动、按需 regrasp 和已验证的 release/finish。测试使用 scripted planner 与 mock executor，不调用真实 GPT 或机器人。
- Runtime 以 `track_cube_until_stable` 为起点，只接受未重放的 target report，检查目标位姿、近似单位四元数、置信度、线/角速度和稳定时长；接着要求 executor 确认相同 target ID 已 held 才开放 cube inspection/turn。持有期间持续校验稳定报告和目标身份。面片观察引用在求解步骤间保持唯一，重抓后重放旧面片帧会进入恢复。每个 `RuntimeStep` 记录 task/sequence、observation ref 和 runtime wall-clock duration。以上是 mock schema gate，尚无实体 tracking/grasp skill adapter。
- `cube_kinematics.py` 提供 canonical URFDLB facelet 的逻辑/运动学状态后端，可逐个应用 solver move 并回放到 solved。它用于验证状态转移和 runtime 合同，不表示 MuJoCo 接触层转动或真实机器人动作。
- `cube_pose.py` 提供 26 个可见 cubie 的整数格点 pose 后端。`scripts/layered_cube_mjcf.py` 另提供实验性 MuJoCo fixture，通过铰链 carrier 和 weld 约束伺服转动选中层，同时将其余 cubie 锚定在世界系。fixture 会渲染 RGB/depth 帧供 decoder 处理，overhead 单面视角会安全返回 `needs_reorient`。伺服未到位时尝试回滚，回滚失败或后置状态校验不一致时要求 reset。状态 oracle 来自 MuJoCo body pose，不是相机。测试只验证约束层转动、渲染解码和状态映射，不包含手部接触、G2 臂控或实体机器人动作。
- `cube_facelets_vision.py` 从调用方同步的左、右腕部 RGB-D 视图（每次最多两路）解码方向规范化的部分 URFDLB facelets。面中心候选必须唯一、两两一致且位于 `cube_size / 6` 范围内；并列歧义返回 `needs_reorient`。测试覆盖稀疏可见面有 5 个贴纸命中时仍可拟合。
- 在 WSL 固定 wrist-camera mounts 下，对 AgiBot G2 仿真模型的空中固定中心位置渲染全部 24 种离散朝向。10 个朝向输出可用 partial facelets，合并得到 53/54 格且无冲突。将唯一不完整的 L 面设为未知后，`infer_missing_face` 返回唯一状态并精确匹配 scramble；`solve_facelets` 得到 22 步并回放至 solved。此为离线仿真姿态扫描和后处理，不包含机器人运动、抓取或 runtime accumulation。
- MuJoCo 4.1.0 G2 转换和 RGB-D 渲染已在 Windows 与 WSL 验证，结果来自仿真模型。WSL 中 stationary 与 seed 123 `motion_then_stop` 场景均报告 `stable_at_end: true`。
- decoder 的 canonical partial-facelet 输出和 `rubik_partial.py` 已接入 mock task runtime。离线姿态扫描仍是手动后处理，没有调用 runtime accumulation。G2 桌面场景中的魔方仍是单刚体。独立 fixture 的层转测试不等于机器人夹持或接触操作。没有验证实际抓取、相机标定或机器人运动。

## 开发环境

Windows 创建虚拟环境并安装测试和仿真 extras：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[test,simulation]"
.venv\Scripts\python.exe -m pytest -q
```

只运行 RGB-D 感知、无需 MuJoCo 时，可改装 vision extra：

```powershell
.venv\Scripts\python.exe -m pip install -e ".[test,vision]"
```

已验证的 WSL 环境为 Ubuntu 24.04.5、Python 3.12.3，虚拟环境位于 `/root/.venvs/rua-rubiks-cube`。WSL 安装命令和 MuJoCo EGL smoke test 见[仿真说明](docs/simulation_setup.md)。

受限技能 planner 默认使用 `gpt-6.2-sol`，通过 `LLM_BASE_URL` 和 `LLM_API_KEY` 配置 OpenAI-compatible endpoint。当前机器未配置 endpoint，未进行 live GPT 调用。
