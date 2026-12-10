# G2 MuJoCo 仿真构建与场景运行

**核对日期：** 2026-12-11

**机器人来源：** EVA-CLIENT `Noietch/EVA-CLIENT`，提交 `3dd210a0be767257a2bf5f7c2ba32e7d3d226c23`，Apache-2.0。

**运行平台：** Windows Python 3.12 或 WSL Ubuntu 24.04。已在 Windows MuJoCo 4.1 和本机 RTX 5080 上完成加载及腕部图像/深度渲染测试。WSL 2 Ubuntu 24.04 已确认可见同一 GPU。

## 安装

```powershell
cd E:\workspace\src\RUA_Rubik-s-Cube
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[test,simulation]"
.venv\Scripts\python.exe -m pytest -q
```

在 WSL 中使用相同项目依赖时，创建 Linux 虚拟环境并使用 `.venv/bin/python`。Windows 创建的 `.venv` 不能跨操作系统复用。

获取固定版本机器人模型到缓存目录，转换脚本读取 URDF 相邻的 `meshes/`，不复制或提交厂商资产。

```powershell
git clone https://github.com/Noietch/EVA-CLIENT.git E:\workspace\cache\rua-eva-client
git -C E:\workspace\cache\rua-eva-client checkout 3dd210a0be767257a2bf5f7c2ba32e7d3d226c23
```

## 转换 G2 和生成场景

转换时需提供 G2 Ominipicker URDF 的绝对路径和输出 MJCF 路径。

```powershell
$urdf = "E:\workspace\cache\rua-eva-client\src\robots\zoo\agibot_g2\assets\g2_description\urdf\G2_rokae_ominipicker.urdf"
$build = "E:\workspace\cache\rua-g2-build"
New-Item -ItemType Directory -Force $build | Out-Null
.venv\Scripts\python.exe scripts\convert_g2_to_mjcf.py $urdf "$build\G2.xml" --smoke-render
.venv\Scripts\python.exe scripts\create_mujoco_scene.py "$build\G2.xml" "$build\stationary.xml" --mode stationary_random --seed 41
.venv\Scripts\python.exe scripts\run_mujoco_scenario.py "$build\stationary.xml" "$build\stationary_run"
```

运动后停止模式使用同一转换结果。

```powershell
.venv\Scripts\python.exe scripts\create_mujoco_scene.py "$build\G2.xml" "$build\motion.xml" --mode motion_then_stop --seed 123
.venv\Scripts\python.exe scripts\run_mujoco_scenario.py "$build\motion.xml" "$build\motion_run" --move-duration 1.5 --settle-duration 1.2
```

输出场景旁有 JSON manifest，其中包含 seed、合法 scramble、54 格状态、魔方起始位置和 yaw。运行输出目录包含左右腕 RGB PNG、对齐渲染时刻的 depth NPY 与 `scenario_report.json`。场景创建时从标准面转打乱生成魔方，并在写出场景前通过合法状态校验。

## 目前已验证的仿真能力

- MuJoCo 模型可加载 58 个上游 URDF link，并输出 59 bodies、46 joints、32 个剩余 actuator 和 86 个 G2 自身几何体。场景另外添加桌面、魔方核心及 54 个贴纸。
- 转换脚本把 `package://g2_description/meshes/...` 安全解析到上游 `meshes/` 目录，将空 material name 规范化，使用上游 14 个 mimic 比例创建 joint equality，使用 4 个自定义闭环关节创建 connect equality，并移除 mimic joints 上的独立 actuator。
- 底盘固定。机械臂使用 EVA-CLIENT 发布的初始关节姿态。当前场景运行器在每个物理步将机器人关节保持在该姿态，魔方目标运动由可复现的有界轨迹生成，随后由 MuJoCo 接触和桌面摩擦完成静止阶段。
- 在 G2 初始姿态下根据魔方工位中心配置腕部相机外参初值，渲染 640×480 RGB 和 depth。场景运行器输出目标物体模拟位姿和用于回放对照的真值静止判定。
- `cube_vision.py` 已从腕部 RGB 与 depth frame 分割红、黄、绿、蓝、橙和白贴纸组件，按像素位置与深度一致性聚类并投影可见贴纸簇追踪点到世界系。`StableCubeTracker` 连续检查平移速度与 RGB 贴纸外观变化，低置信时不开放静止许可。测试在 MuJoCo 渲染的静止和运动后停止 RGB-D 帧上完成，动态阶段未误报 stable。
- 已在项目测试中验证 deterministic scene build、MuJoCo load、合法状态、54 个贴纸、每面的贴纸法向和尺寸、URFDLB 角块相邻关系、五面补全六种缺面/三组 scramble，以及 RGB-D 检测和视觉稳定判定。Windows 上当前完整项目测试为 52 passed。

## 物理和感知限制

`urdf2mjcf==0.2.39` 会丢弃 URDF 非对角惯性项。生成结果能用于模型加载、运动学/渲染检查和桌面场景开发，但这不构成夹爪力学精度或物理抓取可靠性验证。运行前应审阅并解决这些惯性警告。

自定义闭环和 mimic equality 已写进转换结果，但尚未做夹爪开合误差、接触力、滑移、抓取保持、双臂碰撞或 90 度层转的动力学测试。RGB-D 相机外参以 G2 初始姿态和假设工位中心自动瞄准，仍须用腕部 RGB 相机实际标定值替换和复核。

场景运动轨迹仍由仿真控制器驱动。视觉检测从图像和深度输出可见贴纸簇的追踪点，但该点不等于魔方几何中心。静止许可检查世界系追踪点速度和颜色外观变化，外观变化只是朝向运动 proxy，不是角速度估计。贴纸颜色尚未解码为 facelet grid，完整魔方四元数也未估计。魔方当前作为单个刚体，不能通过接触物理模型执行 `rotate_face`。

`rubik_partial.py` 的五面唯一补全算法已实现，但它尚未接收视觉解析器输出。尚无在本机仓库中发现的 G2 抓取/拧面策略 checkpoint。`rua_planner.py` 已有 GPT-6.2-sol OpenAI-compatible client 和模拟客户端测试。该主机尚未配置 `LLM_BASE_URL` 与 `LLM_API_KEY`，因此真实模型服务调用尚未验证。RUA skill executor、九格贴纸颜色解码、第六面补读执行、完整 orientation/角速度估计、实际抓取、重定向、转面和放置闭环仍待实现。
