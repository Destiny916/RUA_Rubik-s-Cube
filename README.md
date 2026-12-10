# RUA Rubik's Cube

使用 RUA 高层任务调度和双臂机器人技能，在仿真桌面场景中跟踪、抓取并操作标准 3×3 魔方。

## 首选平台

AgiBot G2 + Ominipicker 轮式底盘双臂平台。第一阶段将底盘停靠在桌前，验证桌面视觉、抓取、重定向、面转和放置。

桌面魔方场景覆盖两种初始化模式。魔方可以随机出现在桌面可达区域后保持静止，也可以先在有界区域内随机运动并停止。两种模式都要求视觉跟踪确认目标位姿，动态模式还要求平移和朝向稳定后才开放抓取。

## 控制流程

LLM 先根据用户任务请求观察。机器人返回图像引用、魔方物理位姿与静止报告，并按需返回贴纸状态。已提供合法魔方状态时可以跳过贴纸读取。LLM 依据结构化结果逐项调用抓取固定、整颗魔方重定向、指定面转动和放下技能。机器人每步返回执行状态与新观察，LLM 再决定继续、恢复或结束。

整颗魔方重定向用于观察和调整空间朝向。单层 `rotate_face` 用于执行求解器给出的魔方步骤。

## 文档

- [工作流架构](docs/workflow_architecture.md)
- [可行性和分阶段实施计划](docs/implementation-plan.md)
- [G2 MuJoCo 仿真构建与运行](docs/simulation_setup.md)

## 当前阶段

当前实现包含合法魔方状态校验、可复现随机打乱、确定性求解/回放、五面唯一补全、G2 MuJoCo 场景、渲染 RGB-D 贴纸目标跟踪/停止判定和受限的 GPT 技能规划接口。图像九格贴纸状态解码、完整魔方姿态估计、RUA 技能执行器、关节/接触闭环和训练策略仍待实施。

## 开发环境

Windows 或 WSL Ubuntu 24.04 均可创建虚拟环境。安装状态逻辑、测试和 MuJoCo 仿真依赖后运行 `python -m pytest`。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[test,simulation]"
.venv\Scripts\python.exe -m pytest -q
```

高层技能 planner 默认使用 `gpt-6.2-sol`，由 `LLM_BASE_URL` 和 `LLM_API_KEY` 配置 OpenAI-compatible endpoint。planner 每次只输出一个注册技能，并校验当前阶段允许的技能及 solver 的下一步面转。
