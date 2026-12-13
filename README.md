# RUA Rubik's Cube

使用 RUA 高层任务调度和双臂机器人技能，在仿真桌面场景中开发标准 3×3 魔方任务。

## 首选平台

AgiBot G2 + Ominipicker 轮式底盘双臂平台。当前仿真固定底盘停靠在桌前，覆盖随机放置后静止和随机运动后停止两种魔方场景。

## 目标控制流程

LLM 根据任务请求观察。机器人返回图像引用、目标跟踪报告，并按需返回贴纸状态。已提供合法魔方状态时可以跳过贴纸读取。目标架构中，LLM 逐项调用抓取固定、整颗魔方重定向、指定面转动和放下技能，机器人每步返回执行状态与新观察。

`rua_runtime.py` 协调确定性求解器和单技能调度。`scripts.run_g2_rua_runtime` 把它接入固定底盘 G2 的 MuJoCo 仿真。双腕 RGB-D 连续确认静止后才允许抓取，确认持有同一目标后才读面或转动。用户提供合法的 54 格 URFDLB 状态时，可通过 `--initial-facelets` 直接给求解器输入，转动前后仍核验新图像。每次转动必须通过视觉状态核验，求解队列才推进一步。

## 文档

- [工作流架构](docs/workflow_architecture.md)
- [可行性和分阶段实施计划](docs/implementation-plan.md)
- [G2 MuJoCo 仿真构建与运行](docs/simulation_setup.md)

## 当前阶段

- 静止 seed 41 在 Windows 与 WSL 的 RUA 运行入口完成追踪、抓取、首步 `U` 和转后视觉核验，下一步为 `D2`。独立桌面试验还通过了 `U2` 后放置与 D 面朝上后的同实例重抓交接。
- 运动后停止 seed 123 在两端均读到 52 格，完整读取 U、R、F、D、B 五面，唯一合法推理补全 L 面。首步 `B2` 仍待接触轨迹验证。
- WSL 的准备工位验证了两次连续 D 转动，每次均由新的腕部 RGB-D 独立确认，最终几何与 `D2` 一致。从桌面交接后在同一 RUA 任务中完成 `D2` 仍待验证。
- 带场景资产的测试在 WSL 通过 324 项，在 Windows 通过 323 项。Windows 跳过依赖准备工位的 D2 测试。在线 `gpt-6.2-sol` 已驱动追踪、抓取、缺失面补拍和首步 U，完整求解与实体 G2 联调仍待验证。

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

受限技能 planner 默认使用 `gpt-6.2-sol`，通过 `LLM_BASE_URL` 和 `LLM_API_KEY` 配置 OpenAI-compatible endpoint。本机已配置 endpoint 并完成在线单技能仿真调用。技能参数以 JSON schema 提供给模型，返回值仍经阶段白名单、参数校验和 solver 首步检查。
